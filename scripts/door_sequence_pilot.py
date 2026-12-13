"""Matched seed-1729 pilot: can a world model learn which remembered door to update?

Subcommands
  data      render the shared training stream and the development evaluation set
  train     fit one variant on the shared stream (identical data, order and budget)
  evaluate  score a checkpoint on every development episode and both query forks

Training scenes start at 6_100_000 and use the 84 training stripe patterns. Development
scenes are 6_200_000..6_200_215 with the 42 held-out patterns, the same scenes scored by
scripts/door_sequence_controls.py. Nothing here reads door IDs, masks or labels during
training; the scorer uses simulator renderings only to read out the predicted frames.
"""

import argparse
from hashlib import sha256
import json
from multiprocessing import Pool
from pathlib import Path
import resource
import time

import numpy as np
import torch

from afterimage.door_sequences import (CASES, LENGTH, QUERIES, SceneSpec, TIMINGS, build,
                                       libraries, query_candidates, scene_range)
from afterimage import door_sequences
from afterimage.door_world_model import VARIANTS, build_model, door_losses

TRAIN_START = 6_100_000
DEV_START, DEV_SCENES = 6_200_000, 216
EPISODES_PER_BATCH = 6          # each episode contributes both query forks: batch of 12 clips
SEED = 1729


# ----------------------------------------------------------------------------- data

def _train_batch(step):
    rng = np.random.default_rng([SEED, step])
    library, _ = libraries()
    timing = TIMINGS[int(rng.integers(len(TIMINGS)))]
    frames, actions, meta = [], [], []
    visible = None
    for i in range(EPISODES_PER_BATCH):
        seed = TRAIN_START + step * EPISODES_PER_BATCH + i
        scene = SceneSpec.from_seed(seed, library, timing=timing)
        case = CASES[int(rng.integers(len(CASES)))]
        for query in QUERIES:
            ep = build(scene, case, query)
            frames.append(ep.targets)
            actions.append(ep.actions)
            visible = ep.visible
            meta.append(ep.id + "-" + query)
    return step, np.stack(frames), np.stack(actions), visible, meta


def _dev_scene(index):
    _, library = libraries()
    scene = scene_range(DEV_START, DEV_SCENES, library)[index]
    frames, actions, cands, rows = [], [], [], []
    for case in CASES:
        for query in QUERIES:
            ep = build(scene, case, query)
            c = query_candidates(ep)
            frames.append(ep.inputs)
            actions.append(ep.actions)
            cands.append(np.stack([c["status"][0], c["status"][1], c["correct"], c["wrong"]]))
            rows.append(dict(id=ep.id, query=query, arm=case.arm, scene=scene.seed, prior=list(case.prior),
                             swap=case.swap, change=case.change, divergent=int(case.divergent),
                             answer=ep.answer, query_index=scene.query_index,
                             return_index=scene.return_index, layout="".join(scene.layout),
                             pre_wait=scene.pre_wait, blind=scene.blind, forward=scene.forward))
            assert np.array_equal(ep.query_frame, c["correct"])
    return index, np.stack(frames), np.stack(actions), ep.visible, np.stack(cands), rows


def make_data(out, updates, workers, profile="standard"):
    door_sequences.set_sign_profile(profile)
    out.mkdir(parents=True, exist_ok=True)
    clips = EPISODES_PER_BATCH * len(QUERIES)
    shape = (LENGTH + 1, 48, 64, 3)
    train = out / "train"
    train.mkdir(exist_ok=True)
    fr = np.lib.format.open_memmap(train / "frames.npy", "w+", np.uint8, (updates, clips, *shape))
    ac = np.lib.format.open_memmap(train / "actions.npy", "w+", np.uint8, (updates, clips, LENGTH))
    vis = np.lib.format.open_memmap(train / "visible.npy", "w+", bool, (updates, LENGTH + 1))
    ids = [None] * updates
    with Pool(workers, initializer=door_sequences.set_sign_profile, initargs=(profile,)) as pool:
        for step, f, a, v, m in pool.imap_unordered(_train_batch, range(updates), chunksize=16):
            fr[step], ac[step], vis[step], ids[step] = f, a, v, m
    fr.flush(); ac.flush(); vis.flush()
    (train / "ids.json").write_text(json.dumps(ids))
    dev = out / "dev"
    dev.mkdir(exist_ok=True)
    per = len(CASES) * len(QUERIES)
    fr = np.lib.format.open_memmap(dev / "inputs.npy", "w+", np.uint8, (DEV_SCENES, per, *shape))
    ac = np.lib.format.open_memmap(dev / "actions.npy", "w+", np.uint8, (DEV_SCENES, per, LENGTH))
    vis = np.lib.format.open_memmap(dev / "visible.npy", "w+", bool, (DEV_SCENES, LENGTH + 1))
    cd = np.lib.format.open_memmap(dev / "candidates.npy", "w+", np.uint8, (DEV_SCENES, per, 4, 48, 64, 3))
    rows = [None] * DEV_SCENES
    with Pool(workers, initializer=door_sequences.set_sign_profile, initargs=(profile,)) as pool:
        for i, f, a, v, c, r in pool.imap_unordered(_dev_scene, range(DEV_SCENES), chunksize=2):
            fr[i], ac[i], vis[i], cd[i], rows[i] = f, a, v, c, r
    fr.flush(); ac.flush(); vis.flush(); cd.flush()
    (dev / "rows.json").write_text(json.dumps([r for rs in rows for r in rs]))
    digest = {name: file_digest(p) for name, p in [("train_actions", train / "actions.npy"),
                                                    ("train_visible", train / "visible.npy"),
                                                    ("dev_actions", dev / "actions.npy")]}
    (out / "data.json").write_text(json.dumps(dict(updates=updates, clips_per_update=clips,
                                                   train_start=TRAIN_START, dev_start=DEV_START,
                                                   dev_scenes=DEV_SCENES, seed=SEED, sign_profile=profile,
                                                   digests=digest), indent=2))


def file_digest(path):
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- training

def train(data, out, variant, updates, *, subset=None, threads=2, log_every=50, save_every=500, cycle=False, resume=None,
          context=16):
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    frames = np.load(data / "train" / "frames.npy", mmap_mode="r")
    actions = np.load(data / "train" / "actions.npy", mmap_mode="r")
    visible = np.load(data / "train" / "visible.npy", mmap_mode="r")
    available = len(frames) if subset is None else subset
    if updates > len(frames) and subset is None and not cycle:
        raise ValueError("Training stream is shorter than the update budget; pass --cycle to reuse it in order")
    model = build_model(variant, context)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    history, begun, start = [], time.perf_counter(), 1
    if resume is not None:
        # Continue an earlier run of the same variant: weights, optimizer moments and history.
        # Without saved optimizer state the Adam moments restart; this applies equally to every variant.
        snap = torch.load(resume, map_location="cpu", weights_only=True)
        if snap["variant"] != variant:
            raise ValueError("Resume needs a checkpoint of the same variant")
        model.load_state_dict(snap["model"])
        if "optimizer" in snap:
            optimizer.load_state_dict(snap["optimizer"])
        history = json.loads(Path(resume).with_name("training.json").read_text())["history"][:snap["step"]]
        start = snap["step"] + 1
    for step in range(start, updates + 1):
        i = (step - 1) % available
        tick = time.perf_counter()
        f = torch.from_numpy(np.ascontiguousarray(frames[i]))
        a = torch.from_numpy(np.ascontiguousarray(actions[i])).long()
        rec, pred, _ = door_losses(model, f, a, [bool(v) for v in visible[i]])
        loss = 0.5 * rec + pred
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row = dict(step=step, batch=i, loss=float(loss), reconstruction=float(rec), prediction=float(pred),
                   gradient=float(grad), step_seconds=time.perf_counter() - tick)
        history.append(row)
        if step % log_every == 0 or step == updates:
            recent = history[-log_every:]
            print(f"{variant} {step}/{updates} loss={np.mean([r['loss'] for r in recent]):.4f} "
                  f"pred={np.mean([r['prediction'] for r in recent]):.4f} "
                  f"{np.mean([r['step_seconds'] for r in recent]):.3f}s/step", flush=True)
        if step % save_every == 0 or step == updates:
            path = out / f"step-{step:06d}.pt"
            torch.save(dict(variant=variant, step=step, model=model.state_dict(), params=params, context=context,
                            optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), path)
    runtime = dict(variant=variant, context=context, updates=updates, subset=subset, parameters=params, cycle=cycle,
                   resumed_from=None if resume is None else str(resume), resumed_at=start - 1,
                   adam_state_restored=resume is not None and "optimizer" in snap,
                   clips_per_update=int(frames.shape[1]), transitions=updates * int(frames.shape[1]) * (int(frames.shape[2]) - 1),
                   wall_seconds=time.perf_counter() - begun, threads=threads, torch=torch.__version__,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                   mean_transitions_per_second=(updates - start + 1) * int(frames.shape[1]) * (int(frames.shape[2]) - 1) / (time.perf_counter() - begun),
                   checkpoint=str(path), checkpoint_sha256=file_digest(path),
                   data=json.loads((data / "data.json").read_text()))
    (out / "training.json").write_text(json.dumps(dict(runtime=runtime, history=history)))
    return path


# ----------------------------------------------------------------------------- evaluation

def readout(pred, cands):
    """Nearest-candidate readouts on the pixels where the two candidates differ."""
    pred = pred.astype(np.float32)
    out = {}
    for name, (i, j) in (("status", (0, 1)), ("assign", (2, 3))):
        a, b = cands[i].astype(np.float32), cands[j].astype(np.float32)
        mask = np.any(cands[i] != cands[j], axis=-1)
        if not mask.any():
            out[name] = None
            out[name + "_pixels"] = 0
            continue
        ea, eb = np.abs(pred[mask] - a[mask]).mean(), np.abs(pred[mask] - b[mask]).mean()
        out[name] = 0 if ea < eb else 1 if eb < ea else 0.5
        out[name + "_pixels"] = int(mask.sum())
        out[name + "_margin"] = float(eb - ea) if name == "assign" else float(abs(ea - eb))
    truth = cands[2].astype(np.float32)
    door = np.any(cands[0] != cands[1], axis=-1)
    sign = np.any(cands[2] != cands[3], axis=-1) & ~door
    err = np.abs(pred - truth).mean(axis=-1) / 255
    out["l1_full"] = float(err.mean())
    out["l1_door"] = float(err[door].mean())
    out["l1_sign"] = float(err[sign].mean()) if sign.any() else None
    return out


def evaluate(data, checkpoint, out_path, *, scenes=None, threads=2, keep=None):
    torch.set_num_threads(threads)
    snap = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(snap["variant"], snap.get("context", 16))
    model.load_state_dict(snap["model"])
    model.eval()
    inputs = np.load(data / "dev" / "inputs.npy", mmap_mode="r")
    actions = np.load(data / "dev" / "actions.npy", mmap_mode="r")
    visible = np.load(data / "dev" / "visible.npy", mmap_mode="r")
    cands = np.load(data / "dev" / "candidates.npy", mmap_mode="r")
    meta = json.loads((data / "dev" / "rows.json").read_text())
    per = inputs.shape[1]
    rows, kept = [], {}
    count = len(inputs) if scenes is None else scenes
    import afterimage.model as model_module
    original_bias = model_module._epistemic_v3_attn_bias
    calls = []

    def recording_bias(flags, s_kj=None, **kwargs):
        calls.append((flags.detach().clone(), None if s_kj is None else s_kj.detach().clone()))
        return original_bias(flags, s_kj, **kwargs)

    model_module._epistemic_v3_attn_bias = recording_bias
    for s in range(count):
        q = meta[s * per]["query_index"]
        calls.clear()
        with torch.inference_mode():
            _, _, preds = door_losses(model, torch.from_numpy(np.ascontiguousarray(inputs[s])),
                                      torch.from_numpy(np.ascontiguousarray(actions[s])).long(),
                                      [bool(v) for v in visible[s]], train_conf_loss=False,
                                      keep_predictions={q})
        pred = (preds[q].clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
        gate = None
        if calls:
            # The transition after the return frame is call number return_index (one call per step).
            m0 = meta[s * per]
            flags, s_kj = calls[m0["return_index"]]
            k, first, second = m0["return_index"], m0["pre_wait"], m0["pre_wait"] + 6
            conf = flags[:, k].numpy()
            sk = np.ones((len(conf), 2)) if s_kj is None else s_kj[:, k, [first, second]].numpy()
            gate = (conf, sk)
        for c in range(per):
            m = meta[s * per + c]
            r = dict(m)
            r.update(readout(pred[c], cands[s, c]))
            if gate is not None:
                r["gate_conf"] = float(gate[0][c])
                r["gate_first"] = float(gate[0][c] * gate[1][c, 0])
                r["gate_second"] = float(gate[0][c] * gate[1][c, 1])
            r["status_pred"] = r.pop("status")
            r["status_correct"] = None if r["status_pred"] is None else float(r["status_pred"] == m["answer"]) if r["status_pred"] != 0.5 else 0.5
            r["assign_correct"] = None if r["assign"] is None else (1.0 if r["assign"] == 0 else 0.0 if r["assign"] == 1 else 0.5)
            rows.append(r)
            if keep is not None and m["id"] in keep:
                kept[m["id"] + "-" + m["query"]] = pred[c]
    model_module._epistemic_v3_attn_bias = original_bias
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dict(checkpoint=str(checkpoint), checkpoint_sha256=file_digest(checkpoint),
                                        variant=snap["variant"], step=snap["step"], rows=rows)))
    if keep is not None:
        np.savez_compressed(out_path.with_suffix(".npz"), **kept)
    return rows


def summarize(rows):
    """Per-arm visible, hidden and joint status accuracy, plus subgroup rates."""
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["query"]] = r
    out = {}
    arms = sorted({r["arm"] for r in rows}, key=["stable", "repainted", "partly_covered", "fully_hidden"].index)
    for arm in arms + ["all"]:
        eps = [v for v in by.values() if arm == "all" or v["hidden"]["arm"] == arm]
        vis = np.array([e["visible"]["status_correct"] for e in eps])
        hid = np.array([e["hidden"]["status_correct"] for e in eps])
        div = np.array([e["hidden"]["divergent"] for e in eps], bool)
        swap = np.array([e["hidden"]["swap"] for e in eps], bool)
        changed = np.array([e["hidden"]["change"] for e in eps], bool)
        assign = np.array([e["hidden"]["assign_correct"] for e in eps])
        joint = vis * hid
        out[arm] = dict(episodes=len(eps), visible=vis.mean(), visible_changed=vis[changed].mean(),
                        visible_unchanged=vis[~changed].mean(), hidden=hid.mean(),
                        hidden_divergent=hid[div].mean(), hidden_convergent=hid[~div].mean(),
                        hidden_divergent_swap=hid[div & swap].mean(), hidden_divergent_noswap=hid[div & ~swap].mean(),
                        joint=joint.mean(), joint_divergent=joint[div].mean(), assignment=assign.mean(),
                        assignment_divergent=assign[div].mean(),
                        l1_full_hidden=np.mean([e["hidden"]["l1_full"] for e in eps]),
                        l1_door_hidden=np.mean([e["hidden"]["l1_door"] for e in eps]),
                        l1_door_visible=np.mean([e["visible"]["l1_door"] for e in eps]),
                        l1_sign_hidden=np.mean([e["hidden"]["l1_sign"] for e in eps if e["hidden"]["l1_sign"] is not None]))
        if "gate_first" in eps[0]["hidden"]:
            g = [e["hidden"] for e in eps]
            returned_second = np.array([r["swap"] == 0 for r in g])
            gap = np.array([r["gate_second"] - r["gate_first"] for r in g])
            out[arm].update(gate_conf=np.mean([r["gate_conf"] for r in g]),
                            gate_suppress_first=np.mean([r["gate_first"] for r in g]),
                            gate_suppress_second=np.mean([r["gate_second"] for r in g]),
                            gate_selects_returned=np.mean(np.where(returned_second, gap > 0, gap < 0)),
                            gate_gap_when_b_returned=gap[returned_second].mean(),
                            gate_gap_when_a_returned=gap[~returned_second].mean())
    return out


def scene_bootstrap(rows_a, rows_b, key="hidden_divergent", arm="partly_covered", draws=4000, seed=736):
    """Paired scene bootstrap of a difference in hidden-status accuracy on divergent cases."""
    def per_scene(rows):
        acc = {}
        for r in rows:
            if r["query"] == "hidden" and r["arm"] == arm and r["divergent"]:
                acc.setdefault(r["scene"], []).append(r["status_correct"])
        return acc
    a, b = per_scene(rows_a), per_scene(rows_b)
    scenes = sorted(a)
    diff = np.array([np.mean(a[s]) - np.mean(b[s]) for s in scenes])
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(draws, len(diff)))
    return [float(diff.mean()), *np.quantile(diff[idx].mean(axis=1), [0.025, 0.975]).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("data")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--updates", type=int, default=3000)
    d.add_argument("--workers", type=int, default=2)
    d.add_argument("--sign-profile", choices=sorted(door_sequences.SIGN_PROFILES), default="standard")
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--variant", choices=VARIANTS, required=True)
    t.add_argument("--updates", type=int, default=3000)
    t.add_argument("--subset", type=int, help="Cycle over only the first N batches (overfit check)")
    t.add_argument("--threads", type=int, default=2)
    t.add_argument("--cycle", action="store_true", help="Reuse the stream in order when updates exceed its length")
    t.add_argument("--resume", type=Path, help="Continue from a checkpoint saved with optimizer state")
    t.add_argument("--context", type=int, default=16, help="Transformer context window in tokens")
    e = sub.add_parser("evaluate")
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--scenes", type=int)
    e.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.command == "data":
        make_data(args.out, args.updates, args.workers, args.sign_profile)
    elif args.command == "train":
        train(args.data, args.out, args.variant, args.updates, subset=args.subset, threads=args.threads,
              cycle=args.cycle, resume=args.resume, context=args.context)
    else:
        rows = evaluate(args.data, args.checkpoint, args.out, scenes=args.scenes, threads=args.threads)
        print(json.dumps(summarize(rows), indent=1, default=float))


if __name__ == "__main__":
    main()
