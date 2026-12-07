"""Execute the pinned upstream tools and instrument its unmodified pygame loop."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "mini-dreamer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "upstream")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(UPSTREAM))
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.chdir(output)

    import numpy as np
    import pygame
    import torch
    import collect_data
    import eval as evaluation
    import play
    import train
    import world_gen

    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but unavailable. Use --device cpu for the lightweight baseline.")
    torch.set_num_threads(2)
    torch.manual_seed(1729)
    torch.use_deterministic_algorithms(True)
    images, actions, targets = collect_data.collect(3, 36, seed=17)
    assert images.shape == targets.shape == (105, 48, 64, 3)
    assert set(actions.tolist()) == set(world_gen.ACTIONS)

    # Independently replay the collector's first map and verify every stored action/target.
    import random
    grid, palette = world_gen.generate_map(17)
    x = y = world_gen.MAP_SIZE / 2 + 0.5
    angle = random.uniform(0, 2 * np.pi)
    first, x, y, angle = collect_data.systematic_walk(grid, x, y, angle, 18)
    second, _, _, _ = collect_data.random_walk(grid, x, y, angle, 18)
    for i, (frame, action, x, y, angle) in enumerate((first + second)[:-1]):
        assert np.array_equal(images[i], frame) and actions[i] == action
        pose = world_gen.apply_action(grid, x, y, angle, action)
        assert np.array_equal(targets[i], world_gen.render(grid, palette, *pose))

    from PIL import Image
    Image.fromarray(images[0]).save("collector_source.png")
    Image.fromarray(targets[0]).save("collector_target.png")

    # Call the stock training loop. This patch implements the harness's explicit CPU mode.
    with patch.object(torch.cuda, "is_available", return_value=args.device == "cuda"):
        model = train.train(epochs=2, batch_size=8)
    assert next(model.parameters()).device.type == args.device
    history = np.load("training_history.npy")
    assert np.isfinite(history).all()
    loaded = train.WorldModel.load("model.pt", device=args.device)
    with torch.inference_mode():
        pred, *_ = loaded(play.obs_to_tensor(images[0], args.device),
                          torch.tensor([int(actions[0])], device=args.device))
    assert pred.shape == (1, 3, 48, 64) and pred.isfinite().all()
    real_frames = []
    evaluation_inputs = []

    def rendered(*args):
        image = world_gen.render(*args)
        real_frames.append(image)
        return image

    def evaluation_input(image, device):
        evaluation_inputs.append(image)
        return play.obs_to_tensor(image, device)

    with (patch.object(evaluation, "render", rendered),
          patch.object(evaluation, "obs_to_tensor", evaluation_input)):
        evaluation.evaluate()
    assert len(real_frames) == len(evaluation_inputs) == 17
    assert all(np.array_equal(real, source) for real, source in zip(real_frames, evaluation_inputs))

    # Run the actual window loop under SDL's dummy driver with injected keyboard input.
    # 36 movements, toggling Pure Dream at the third move and quitting after capture.
    original_flip = pygame.display.flip
    original_add = play.OnlineTrainer.add_transition
    original_train = play.OnlineTrainer._train_step
    original_tensor = play.obs_to_tensor
    trace = {"buffer_steps": [], "optimizer_steps": [], "inputs": [], "target_equal_to_input": []}
    pygame_events = iter(range(37))
    frame = 0
    last_target = None

    def events():
        index = next(pygame_events)
        if index == 2:
            return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p)]
        if index == 36:
            return [pygame.event.Event(pygame.QUIT)]
        return []

    class Keys:
        def __getitem__(self, key):
            return key == (pygame.K_w, pygame.K_d, pygame.K_a)[frame % 3] and frame < 36

    def flip():
        nonlocal frame
        if frame in (1, 3, 35):
            pygame.image.save(pygame.display.get_surface(), f"play_{frame:02d}.png")
        original_flip()
        frame += 1

    def digest(image):
        return hashlib.sha256(image.tobytes()).hexdigest()

    def add(trainer, source, action, target):
        nonlocal last_target
        last_target = target
        trace["buffer_steps"].append(frame)
        return original_add(trainer, source, action, target)

    def update(trainer):
        trace["optimizer_steps"].append(frame)
        return original_train(trainer)

    def encode(image, device):
        trace["inputs"].append(digest(image))
        if last_target is not None:
            trace["target_equal_to_input"].append(bool(np.array_equal(image, last_target)))
        return original_tensor(image, device)

    with (patch.object(torch.cuda, "is_available", return_value=args.device == "cuda"),
          patch.object(pygame.event, "get", events), patch.object(pygame.key, "get_pressed", Keys),
          patch.object(pygame.display, "flip", flip), patch.object(play, "obs_to_tensor", encode),
          patch.object(play.OnlineTrainer, "add_transition", add),
          patch.object(play.OnlineTrainer, "_train_step", update)):
        play.run_play(scale=4)

    assert trace["target_equal_to_input"][:3] == [True] * 3
    assert not any(trace["target_equal_to_input"][3:])
    assert trace["buffer_steps"] == list(range(36))
    assert trace["optimizer_steps"] == list(range(31, 36))
    online = train.WorldModel.load("model_online.pt", device=args.device)
    assert any(not torch.equal(before, after) for before, after in zip(loaded.parameters(), online.parameters()))
    trace.update(device=args.device, history=history.tolist(), transitions=len(actions),
                 action_counts=np.bincount(actions, minlength=4).tolist(),
                 torch=torch.__version__, maps=[17, 18, 19], eval_seed=99,
                 evaluation_target_conditioned_frames=len(evaluation_inputs) - 1)
    Path("trace.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
