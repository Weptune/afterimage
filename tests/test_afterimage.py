import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from afterimage.data import Windows, collect
from afterimage.environment import Action, World
from afterimage.experiments import Trial, _evaluate, closure_actions, run, trials
from afterimage.imagination import FrozenPredictor
from afterimage.memory import MIN_REVEAL_MSE, execute_pair, matched_pairs
from afterimage.metrics import measure
from afterimage.model import WorldModel, sequence_losses
from afterimage.recording import Session, replay
from afterimage.server import Lab
from afterimage.training import checkpoint, fit, read_config

ROOT = Path(__file__).resolve().parents[1]


def small_config():
    config = read_config(ROOT / "configs/smoke.json")
    config["model"] = dict(shape=[16, 24], channels=4, latent=8, hidden=12, kind="recurrent")
    config["data"].update(train_seeds=[17], validation_seeds=[401], steps=6, episodes_per_world=1)
    config["evaluation"].update(test_seeds=[901], horizons=[1, 2, 3], episodes_per_world=1)
    config["training"].update(updates=4, batch=2, sequence=2, validation_batches=1,
                              validate_every=2, checkpoint_every=2)
    return config


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(1234)
        self.config = small_config()
        self.shape = self.config["model"]["shape"]
        self.model = WorldModel(**self.config["model"])

    def test_deterministic_world_and_variants(self):
        np.random.seed(43)
        expected = np.random.random()
        np.random.seed(43)
        left = World(70, shape=self.shape, angle=0.31)
        right = World(70, shape=self.shape, angle=0.31)
        self.assertEqual(np.random.random(), expected)
        self.assertEqual(left.observe().shape, (16, 24, 3))
        self.assertEqual(left.observe().dtype, np.uint8)
        np.testing.assert_array_equal(left.grid, World(70, variant="palette").grid)
        self.assertFalse(np.array_equal(left.grid, World(70, variant="layout").grid))
        for action in [Action.LEFT, Action.FORWARD, Action.BACKWARD, Action.RIGHT, Action.WAIT]:
            np.testing.assert_array_equal(left.step(action), right.step(action))
        with self.assertRaises(ValueError):
            left.step(-1)

    def test_dataset_alignment_integrity_and_splits(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "data"
            collect(directory, self.config)
            train = Windows(directory, "train", 3)
            valid = Windows(directory, "validation", 3)
            self.assertEqual(len(train), 4)
            self.assertEqual(len(valid), 4)
            manifest = train.manifest["episodes"]
            self.assertNotEqual(manifest[0]["layout"], manifest[1]["layout"])
            frames, actions = train[0]
            world = World(17, shape=self.shape, angle=manifest[0]["angle"])
            np.testing.assert_array_equal(frames[0], world.observe())
            for i, action in enumerate(actions):
                np.testing.assert_array_equal(frames[i + 1], world.step(action))
            np.testing.assert_array_equal(train[1][0][:-1], frames[1:])
            del train, valid, frames, actions  # Release Windows file mappings before corrupting the fixture.
            np.save(directory / f"{manifest[0]['prefix']}-actions.npy", np.repeat(np.uint8(255), 6))
            with self.assertRaisesRegex(ValueError, "Corrupt episode"):
                Windows(directory, "train", 3)

    def test_prediction_target_is_scored_after_transition(self):
        class Spy:
            def initial(self, x):
                return x

            def condition(self, x, state):
                self.current = x
                return x

            def transition(self, state, action):
                return state + action.view(-1, 1, 1, 1) / 255

            def decode(self, state):
                return state

        frames = torch.zeros(1, 4, 16, 24, 3, dtype=torch.uint8)
        frames[:, 0] = 10
        frames[:, 1] = 11
        frames[:, 2] = 15
        frames[:, 3] = 17
        actions = torch.tensor([[1, 4, 2]])
        reconstruction, prediction = sequence_losses(Spy(), frames, actions)
        self.assertEqual(reconstruction.item(), 0)
        self.assertLess(prediction.item(), 1e-7)
        _, shifted = sequence_losses(Spy(), frames.flip(1), actions)
        self.assertGreater(shifted.item(), 0.01)

    def test_recurrence_action_encoding_and_shapes(self):
        obs = torch.zeros(2, 3, 16, 24)
        observed = self.model.condition(obs, self.model.initial(obs))
        left = self.model.transition(observed, torch.tensor([0, 4]))
        self.assertEqual(tuple(left.memory.shape), (2, 12))
        self.assertEqual(tuple(left.latent.shape), (2, 8))
        self.assertEqual(tuple(self.model.decode(left).shape), (2, 3, 16, 24))
        self.assertFalse(torch.equal(left.memory[0], left.memory[1]))
        advanced = self.model.condition(obs, left)
        self.assertTrue(torch.equal(advanced.memory, left.memory))
        self.assertFalse(torch.equal(self.model.transition(advanced, torch.tensor([0, 4])).memory, left.memory))

    def test_dream_never_observes_after_initial_frame_and_parameters_are_frozen(self):
        predictor = FrozenPredictor(self.model)
        world = World(17, shape=self.shape)
        first = world.observe()
        dream = predictor.dream(first)
        reference = dream.fork()
        before = [param.clone() for param in predictor._model.parameters()]
        with patch.object(predictor._model.encoder, "forward", side_effect=AssertionError("sensor accessed")):
            for action in (Action.LEFT, Action.FORWARD, Action.WAIT):
                world.step(Action.RIGHT)
                result = dream.step(action)
                expected = reference.step(action)
                np.testing.assert_array_equal(result.pixels, expected.pixels)
                result.latent[:] = 999
                np.testing.assert_array_equal(dream._state.latent.cpu(), reference._state.latent.cpu())
        self.assertEqual(dream.horizon, 3)
        for old, new in zip(before, predictor._model.parameters()):
            self.assertFalse(new.requires_grad)
            self.assertTrue(torch.equal(old, new))

    def test_prediction_and_dream_compare_against_post_action_truth(self):
        predictor = FrozenPredictor(self.model)
        session = Session(predictor, self.shape, 17)
        oracle = World(17, shape=self.shape)
        with patch.object(predictor, "observe", wraps=predictor.observe) as encodes:
            row = session.step(Action.FORWARD)
            self.assertEqual(encodes.call_count, 1)
            np.testing.assert_array_equal(encodes.call_args.args[0], oracle.step(Action.FORWARD))
            np.testing.assert_array_equal(row["real"], oracle.observe())
            session.set_mode("dream")
            self.assertEqual(encodes.call_count, 2)
            session.step(Action.RIGHT)
            self.assertEqual(encodes.call_count, 2)
        self.assertFalse(session.records[-1]["status"]["observation_input"])
        session.set_mode("reality")
        self.assertIsNone(session.step(Action.WAIT)["status"]["metrics"])

    def test_metrics(self):
        x = np.zeros((16, 24, 3))
        y = np.full((16, 24, 3), 0.5)
        same = measure(x, x)
        self.assertEqual(same, dict(mse=0, mae=0, ssim=1, psnr=None))
        changed = measure(x, y)
        self.assertAlmostEqual(changed["mse"], 0.25)
        self.assertAlmostEqual(changed["mae"], 0.5)
        self.assertAlmostEqual(changed["psnr"], 6.0205999)
        self.assertLess(changed["ssim"], 0.001)

    def test_recording_synchronization_and_exact_replay(self):
        predictor = FrozenPredictor(self.model)
        session = Session(predictor, self.shape, 17)
        for mode, action in (("prediction", Action.RIGHT), ("dream", Action.FORWARD),
                             ("dream", Action.LEFT), ("reality", Action.WAIT)):
            session.set_mode(mode)
            session.step(action)
        session.set_mode("prediction")
        session.set_mode("reality")
        session.step(Action.WAIT)
        with TemporaryDirectory() as tmp:
            path = session.save(Path(tmp) / "source.npz")
            target = replay(predictor, path, Path(tmp) / "copy.npz")
            with np.load(path, allow_pickle=False) as original, np.load(target, allow_pickle=False) as duplicate:
                for key in ("real", "predicted", "error", "memory", "latent"):
                    self.assertEqual(len(original[key]), 5)
                    np.testing.assert_array_equal(original[key], duplicate[key])
                metadata = json.loads(str(original["metadata"]))
                self.assertEqual([frame["horizon"] for frame in metadata["frames"]], [1, 1, 2, 0, 0])
                self.assertEqual([frame["action"] for frame in metadata["frames"]], [3, 0, 2, 4, 4])
                self.assertEqual(sorted(frame["seconds"] for frame in metadata["frames"]),
                                 [frame["seconds"] for frame in metadata["frames"]])

    def test_checkpoint_resume_is_exact_on_cpu(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            collect(data, self.config)
            uninterrupted = fit(self.config, data, Path(tmp) / "full", torch.device("cpu"))
            paused = fit(self.config, data, Path(tmp) / "paused", torch.device("cpu"), stop_after=2)
            resumed = fit(self.config, data, Path(tmp) / "paused", torch.device("cpu"), resume=paused)
            ref, reference = checkpoint(uninterrupted, "cpu")
            actual, restored = checkpoint(resumed, "cpu")
            self.assertEqual(restored["step"], 4)
            self.assertEqual(restored["config"], reference["config"])
            for old, new in zip(ref.parameters(), actual.parameters()):
                self.assertTrue(torch.equal(old, new))
            first = run(uninterrupted, "cpu", Path(tmp) / "trial-a")
            second = run(resumed, "cpu", Path(tmp) / "trial-b")
            self.assertEqual(first["horizon"], second["horizon"])
            self.assertEqual(first["spatial"], second["spatial"])
            lab = Lab(uninterrupted.parent, Path(tmp) / "recordings", "cpu")
            prediction = lab.execute(dict(command="step", action=int(Action.LEFT)))
            self.assertIn("predicted", prediction)
            idle = lab.execute(dict(command="mode", mode="reality"))
            self.assertEqual(idle["mode"], "reality")
            self.assertNotIn("predicted", idle)
            history = lab.execute(dict(command="seek", index=1))
            self.assertEqual(history["mode"], "prediction")
            self.assertEqual(history["live_mode"], "reality")
            self.assertTrue(history["viewing_history"])

    def test_trials_are_reproducible_and_spatial_loops_close(self):
        settings = self.config["evaluation"]
        a = next(trials([901], settings))
        b = next(trials([901], copy.deepcopy(settings)))
        self.assertEqual(a.angle, b.angle)
        np.testing.assert_array_equal(a.actions, b.actions)
        for actions in closure_actions().values():
            world = World(a.seed, angle=0.37)
            source = world.observe()
            for action in actions:
                world.advance(action)
            np.testing.assert_array_equal(source, world.observe())
        predictor = FrozenPredictor(self.model)
        self.assertEqual(list(_evaluate(Trial(901, 0, a.angle, a.actions), self.shape, [1], {"s": predictor})),
                         list(_evaluate(Trial(901, 0, b.angle, b.actions), self.shape, [1], {"s": predictor})))

    def test_memory_transplant_preserves_anchor_and_reuses_donor_state(self):
        pair = next(matched_pairs(self.shape, set(), [910, 918, 942, 944]))
        values, frames, trace = execute_pair(FrozenPredictor(self.model), pair, [0, 2])
        self.assertEqual(frames.shape, (2, 2, 5, *self.shape, 3))
        self.assertEqual(len(trace), 12)
        self.assertGreater(max(row["latent_rms"] for row in trace), 0)
        self.assertGreater(values[0]["hidden_rms"], 0)
        self.assertGreaterEqual(values[0]["reveal_mse"], MIN_REVEAL_MSE)
        self.assertEqual(values[0]["reveal_mse"], values[1]["reveal_mse"])
        np.testing.assert_array_equal(frames[:, 0, 0], frames[:, 1, 0])
        np.testing.assert_array_equal(frames[:, 0, 2], frames[:, 1, 3])
        np.testing.assert_array_equal(frames[:, 0, 3], frames[:, 1, 2])
        np.testing.assert_array_equal(frames[:, 0, 4], frames[:, 1, 4])


if __name__ == "__main__":
    unittest.main()
