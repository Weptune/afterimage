"""Build a frozen cohort from geometry, then evaluate checkpoints on its action scripts."""

import argparse
from copy import copy
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch

from .environment import Action, World, build_map, fingerprint
from ._vendor.world_gen import FOV, TURN_SPEED
from .experiments import identity
from .model import observation_tensor
from .training import atomic_json, checkpoint, select_device

DETOUR_LENGTH = 24 + 3 + 3

def route(turn, back, depth):
    # One complete rotation, a reversal, and a final approach to the query.
    return [back] * 24 + [turn] * 3 + [back] * 3 + [turn] * depth


def build(config, output):
    if (config["observed_headings"] != [0, 2, 4, 6, 8] or config["query_headings"] != [4, 6, 8]
            or not config["waits"] or min(config["waits"]) < 0 or config["pairs"] < 1):
        raise ValueError("This protocol uses even observed headings through 8 and queries 4, 6 or 8")
    output.mkdir(parents=True, exist_ok=False)
    rows, histories, targets, used = [], [], [], set()
    for seed in range(config["seed_start"], config["seed_stop"]):
        index = len(rows)
        sign = (1, -1)[index % 2]
        depth = config["query_headings"][(index // 2) % len(config["query_headings"])]
        wait = config["waits"][(index // (2*len(config["query_headings"]))) % len(config["waits"])]
        turn, back = (Action.RIGHT, Action.LEFT) if sign == 1 else (Action.LEFT, Action.RIGHT)
        templates = [World(seed, shape=config["shape"], variant=v) for v in ("standard", "layout")]
        hashes = [fingerprint(w.grid) for w in templates]
        if hashes[0] == hashes[1] or used.intersection(hashes):
            continue
        for yaw in range(8):
            angle = (yaw + 0.137) * math.tau / 8
            worlds = [copy(w) for w in templates]
            for w in worlds:
                w.pose = (*w.pose[:2], angle)
            anchor = worlds[0].native_observation()
            if not np.array_equal(anchor, worlds[1].native_observation()):
                continue
            frames = [np.stack([w.observe() for w in worlds])]
            for step in range(1, 9):
                for w in worlds:
                    w.advance(turn)
                if step in config["observed_headings"]:
                    frames.append(np.stack([w.observe() for w in worlds]))
            for _ in range(8):
                for w in worlds:
                    w.advance(back)
            if not all(np.array_equal(w.native_observation(), anchor) for w in worlds):
                continue
            # Save actual end frames from the evaluation route, including the detour.
            ends = []
            for step, action in enumerate(route(turn, back, depth), 1):
                for w in worlds:
                    w.advance(action)
                if step in (DETOUR_LENGTH+depth-1, DETOUR_LENGTH+depth):
                    ends.append(np.stack([w.observe() for w in worlds]))
            differences = [float(np.mean(((x[0].astype(float)-x[1])/255)**2)) for x in ends]
            if min(differences) < config["minimum_reveal_mse"]:
                continue
            if not np.array_equal(ends[1], frames[depth//2]):
                continue
            histories.append(frames)
            targets.append(ends)
            used.update(hashes)
            rows.append(dict(seed=seed, angle=angle, sign=sign, depth=depth, waits=wait, layouts=hashes,
                             anchor_sha256=sha256(anchor.tobytes()).hexdigest(), reveal_mse=differences))
            break
        if len(rows) == config["pairs"]:
            break
    if len(rows) < config["pairs"]:
        raise ValueError(f"Found only {len(rows)} eligible pairs")
    np.savez_compressed(output / "frames.npz", contexts=np.asarray(histories), targets=np.asarray(targets))
    atomic_json(output / "cohort.json", dict(config=config, pairs=rows,
        frames_sha256=sha256((output / "frames.npz").read_bytes()).hexdigest()))
    print(f"Collected {len(rows)} pairs through seed {rows[-1]['seed']}", flush=True)


def single_batch(model, frames, rows, device):
    # Pair lanes stay adjacent. All lane-dependent swaps are within a matched pair.
    obs = [observation_tensor(np.ascontiguousarray(x.reshape(-1, *x.shape[-3:])), device)
           for x in frames.swapaxes(0, 1)]
    angles = torch.tensor([v["sign"] for v in rows], device=device).repeat_interleave(2)
    turn = torch.where(angles == 1, Action.RIGHT, Action.LEFT)
    back = torch.where(angles == 1, Action.LEFT, Action.RIGHT)
    wait = torch.full_like(turn, Action.WAIT)
    anchor = obs[0]
    state = model.condition(anchor, model.initial(anchor))
    for t in range(1, 9):
        state = model.transition(state, turn)
        if t % 2 == 0:
            state = model.condition(obs[t//2], state)
    for _ in range(8):
        state = model.transition(state, back)
    state = model.condition(anchor, state)
    for _ in range(rows[0]["waits"]):
        state = model.condition(anchor, model.transition(state, wait))
    depths = torch.tensor([v["depth"] for v in rows], device=device).repeat_interleave(2)
    start_read = DETOUR_LENGTH + min(v["depth"] for v in rows) - 1
    end_depth = max(v["depth"] for v in rows)
    lane = torch.arange(len(anchor), device=device)
    neighbor = lane ^ 1
    blank = model.condition(anchor, model.initial(anchor))
    donor_h = state._replace(memory=state.memory[neighbor])
    variants = {"keep": state, "erase": blank, "gru_swap": donor_h}
    if state.views is not None:
        assert bool((state.views.heading == 0).all())
        assert not state.views.seen[lane, ((depths-1)*angles) % 24].any()
        assert state.views.seen[lane, (depths*angles) % 24].all()
        for action in (Action.FORWARD, Action.BACKWARD):
            moved = model.transition(state, torch.full_like(wait, action))
            assert not moved.views.seen.any()
            fallback = model.decoder(torch.cat((moved.memory, moved.latent), -1))
            # Reuse the very same fallback tensor so this tests visual routing,
            # independent of round-off between two CUDA decoder invocations.
            torch.testing.assert_close(model.view_memory.read(moved.views, fallback), fallback, rtol=0, atol=0)
        changed = state.views._replace(images=state.views.images[neighbor], seen=state.views.seen[neighbor])
        variants.update(view_swap=state._replace(views=changed), full_swap=donor_h._replace(views=changed))
    else:
        variants["full_swap"] = donor_h
    forecasts = {}
    for key, initial in variants.items():
        # Condition on identical anchor pixels to refresh the latent after intervention.
        s = model.condition(anchor, initial)
        queries = [torch.empty_like(anchor), torch.empty_like(anchor)]
        for t, action in enumerate(route(turn, back, end_depth), 1):
            s = model.transition(s, action)
            if t >= start_read:
                image = model.decode(s)
                for offset, target in enumerate(queries):
                    mask = t == (DETOUR_LENGTH+depths-1+offset)
                    target[mask] = image[mask]
        forecasts[key] = torch.stack(queries, dim=1)
    cached = torch.stack(obs, dim=1)[lane, depths//2]
    forecasts["cached_neighbor"] = torch.stack([cached, cached], dim=1)
    return {k:v.permute(0,1,3,4,2).cpu().numpy().reshape(len(rows),2,2,*frames.shape[-3:])
            for k,v in forecasts.items()}


@torch.inference_mode()
def score(path, data, output, device, known_geometry=False):
    model, saved = checkpoint(path, device)
    if known_geometry:
        if model.view_memory is None or model.view_memory.code_width:
            raise ValueError("The full-RGB geometry control requires a raw visual memory")
        model.view_memory.pixels_per_turn.fill_(saved["config"]["model"]["shape"][1] * TURN_SPEED / FOV)
    cohort = json.loads((data / "cohort.json").read_text())
    cohort_digest = sha256((data / "frames.npz").read_bytes()).hexdigest()
    if cohort_digest != cohort["frames_sha256"]:
        raise ValueError("Cohort frame digest mismatch")
    excluded = {fingerprint(build_map(s)[0]) for split in ("train_seeds","validation_seeds")
                for s in saved["config"]["data"][split]}
    used = [h for row in cohort["pairs"] for h in row["layouts"]]
    assert len(used) == len(set(used)) and not excluded.intersection(used)
    with np.load(data / "frames.npz", allow_pickle=False) as archive:
        contexts, targets = archive["contexts"], archive["targets"]
    rows = cohort["pairs"]
    scored = [dict(**r, scores={}) for r in rows]
    gallery = {}
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    for delay in sorted({r["waits"] for r in rows}):
        positions = [i for i,r in enumerate(rows) if r["waits"] == delay]
        for start in range(0, len(positions), 12):
            idx = positions[start:start+12]
            forecasts = single_batch(model, contexts[idx], [rows[i] for i in idx], device)
            # Targets are read for scoring only after all action-only forecasts have returned.
            actual = targets[idx].swapaxes(1,2).astype(np.float64)/255
            for name, pred in forecasts.items():
                own = np.mean((pred-actual)**2, axis=(-3,-2,-1))
                other = np.mean((pred-actual[:,::-1])**2, axis=(-3,-2,-1))
                for i,pos in enumerate(idx):
                    scored[pos]["scores"][name] = dict(mse=own[i].tolist(),
                            own=(own[i]<other[i]).tolist(), donor=(other[i]<own[i]).tolist())
                if name not in gallery:
                    gallery[name] = np.empty((len(rows), *pred.shape[1:]), dtype=np.uint8)
                gallery[name][idx] = np.rint(np.clip(pred,0,1)*255).astype(np.uint8)
    summary = {}
    for name in gallery:
        vals = [r["scores"][name] for r in scored]
        summary[name] = {k:np.mean([v[k] for v in vals],axis=(0,1)).tolist() for k in ("mse","own","donor")}
    checks = {}
    if model.view_memory:
        config = cohort["config"]
        checks = dict(correct=min(summary["keep"]["own"]) >= config["minimum_correct_fraction"],
                      transplanted=min(summary["view_swap"]["donor"]) >= config["minimum_donor_fraction"],
                      hidden_only=min(summary["gru_swap"]["own"]) >= config["minimum_correct_fraction"],
                      withheld_improvement=summary["keep"]["mse"][0] <= (1-config["minimum_mse_reduction_vs_nearest_view"])*summary["cached_neighbor"]["mse"][0])
    atomic_json(output/"scores.json", dict(checkpoint=identity(path,saved["step"]), init_seed=saved.get("codec",{}).get("init_seed",saved["config"]["seed"]),
                device=str(device), full_rgb_known_geometry=known_geometry, cohort_sha256=cohort_digest, config=cohort["config"], queries=["withheld","seen"],
                summary=summary, checks=checks, pairs=scored))
    np.savez_compressed(output/"gallery.npz", truth=targets.swapaxes(1,2), anchor=contexts[:,0], **gallery)
    print(output, summary, checks, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["collect", "score"])
    parser.add_argument("--config", type=Path, default=Path("configs/wall-stress.json"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--known-geometry", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        build(json.loads(args.config.read_text()), args.out)
    else:
        score(args.checkpoint, args.data, args.out, select_device(args.device), args.known_geometry)


if __name__ == "__main__":
    main()
