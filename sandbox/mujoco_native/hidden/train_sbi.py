"""Task 2 On-the-Fly Mixed-Precision GPU Trainer for `HiddenMechanismSBI` (~2M params, fits 4 GB VRAM).

Streams fresh simulated worlds continuously on CPU (12-thread compiled C `passive_cb.dll + mujoco.rollout`)
in a background thread while training `HiddenMechanismSBI` on the RTX 3050 with FP16 AMP + gradient
accumulation. Evaluates periodically on a fixed held-out-machine validation set and saves the best
checkpoint to `hidden/_checkpoints/sbi_v1.pt`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import queue
import sys
import threading
from time import perf_counter

import mujoco.rollout as mj_rollout
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hidden.sbi_features import generate_sbi_chunk
from hidden.sbi_model import HiddenMechanismSBI, collate_sbi_batch, count_parameters

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
CKPT_DIR = Path(__file__).resolve().parent / "_checkpoints"
OUT_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"


def _producer_loop(
    out_q: queue.Queue,
    stop_ev: threading.Event,
    seed: int,
    chunk_size: int,
    nthread: int,
) -> None:
    rng = np.random.default_rng(seed)
    std_cache = {}
    with mj_rollout.Rollout(nthread=nthread) as pool:
        try:
            while not stop_ev.is_set():
                eps = generate_sbi_chunk(rng, n_episodes=chunk_size, mode="train", nthread=nthread, rollout_pool=pool, std_cache=std_cache)
                if not eps:
                    continue
                while not stop_ev.is_set():
                    try:
                        out_q.put(eps, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            out_q.put(exc)


@torch.no_grad()
def evaluate_episodes(model: HiddenMechanismSBI, episodes: list[dict], batch_size: int = 64, device: str = "cuda") -> dict[str, float]:
    model.eval()
    totals = {"nll_total": 0.0, "nll_stop": 0.0, "nll_disc": 0.0, "nll_ptr": 0.0, "nll_cont": 0.0}
    n_batches = 0
    for i in range(0, len(episodes), batch_size):
        sub = episodes[i : i + batch_size]
        batch = collate_sbi_batch(sub, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            _, met = model.compute_loss(batch)
        for k in totals:
            totals[k] += met[k]
        n_batches += 1
    return {k: round(v / max(1, n_batches), 4) for k, v in totals.items()}


def train(
    *,
    total_episodes: int = 40000,
    batch_size: int = 64,
    accum_steps: int = 2,
    lr: float = 6e-4,
    d_model: int = 160,
    nhead: int = 5,
    num_layers: int = 4,
    dim_ff: int = 448,
    val_episodes: int = 512,
    eval_every_steps: int = 60,
    seed: int = 20261222,
    nthread: int = 12,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "sbi_v1.pt"

    print(f"[TRAIN] Device={device} | Building fixed held-out validation set ({val_episodes} episodes)...", flush=True)
    t_val0 = perf_counter()
    val_rng = np.random.default_rng(seed + 99991)
    with mj_rollout.Rollout(nthread=nthread) as vpool:
        val_eps = generate_sbi_chunk(val_rng, n_episodes=val_episodes, mode="val", nthread=nthread, rollout_pool=vpool)
    print(f"[TRAIN] Validation set ready: {len(val_eps)} episodes in {perf_counter()-t_val0:.1f}s", flush=True)

    model = HiddenMechanismSBI(
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_ff=dim_ff,
        n_mdn=4,
        dropout=0.05,
    ).to(device)
    n_params = count_parameters(model)
    print(f"[TRAIN] HiddenMechanismSBI parameters: {n_params:,} (d={d_model}, L={num_layers}, H={nhead})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    passes_per_chunk = 3
    total_opt_steps = max(1, (total_episodes * passes_per_chunk) // (batch_size * accum_steps))
    warmup_steps = max(25, total_opt_steps // 15)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Start background C simulator episode producer
    q: queue.Queue = queue.Queue(maxsize=6)
    stop_ev = threading.Event()
    chunk_size = batch_size * 4  # 256 episodes per chunk
    prod = threading.Thread(
        target=_producer_loop,
        args=(q, stop_ev, seed + 777, chunk_size, nthread),
        daemon=True,
    )
    prod.start()

    # Keep a rolling replay buffer of 2048 recent episodes so each generated episode gets ~3 SGD passes
    # (dramatically boosts sample efficiency & GPU utilization while staying 100% online on-the-fly!)
    replay_cap = 2048
    replay: list[dict] = []
    rng_buf = np.random.default_rng(seed + 31337)
    generated_total = 0

    best_val = float("inf")
    history = []
    opt_step = 0
    t_start = perf_counter()

    # Initial validation score before training
    init_val = evaluate_episodes(model, val_eps, batch_size=batch_size, device=device)
    print(f"[STEP    0/{total_opt_steps}] val_nll={init_val['nll_total']:.4f} ({init_val})", flush=True)
    history.append({"step": 0, "episodes": 0, "wall_s": 0.0, "val": init_val})

    try:
        # Warm fill buffer with 2 chunks
        while len(replay) < min(512, replay_cap):
            chunk = q.get()
            if isinstance(chunk, BaseException):
                raise chunk
            replay.extend(chunk)
            generated_total += len(chunk)

        while generated_total < total_episodes:
            chunk = q.get()
            if isinstance(chunk, BaseException):
                raise chunk
            generated_total += len(chunk)
            replay.extend(chunk)
            if len(replay) > replay_cap:
                replay = replay[-replay_cap:]

            # Run `passes_per_chunk` optimizer updates per fresh chunk (~3 passes over fresh data + replay mix)
            n_micro = max(accum_steps, (len(chunk) * passes_per_chunk) // batch_size)
            model.train()
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            tr_losses = []

            for _ in range(n_micro):
                # Mix 50% freshest chunk + 50% rolling replay buffer
                n_fresh = min(batch_size // 2, len(chunk))
                n_old = batch_size - n_fresh
                idx_f = rng_buf.integers(0, len(chunk), size=n_fresh)
                idx_r = rng_buf.integers(0, len(replay), size=n_old)
                mb = [chunk[i] for i in idx_f] + [replay[i] for i in idx_r]
                batch = collate_sbi_batch(mb, device=device)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    loss, _ = model.compute_loss(batch)
                    loss_scaled = loss / accum_steps
                scaler.scale(loss_scaled).backward()
                tr_losses.append(float(loss.item()))
                accum_cnt += 1

                if accum_cnt == accum_steps:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    accum_cnt = 0
                    opt_step += 1

                    if opt_step % eval_every_steps == 0 or generated_total >= total_episodes:
                        val_met = evaluate_episodes(model, val_eps, batch_size=batch_size, device=device)
                        wall_s = perf_counter() - t_start
                        tr_mean = float(np.mean(tr_losses[-20:])) if tr_losses else float("nan")
                        peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if device == "cuda" else 0.0
                        history.append({
                            "step": opt_step,
                            "episodes": generated_total,
                            "wall_s": round(wall_s, 1),
                            "train_nll": round(tr_mean, 4),
                            "val": val_met,
                            "lr": round(float(sched.get_last_lr()[0]), 6),
                        })
                        improved = val_met["nll_total"] < best_val
                        if improved:
                            best_val = val_met["nll_total"]
                            torch.save(
                                {
                                    "model_state": model.state_dict(),
                                    "config": {
                                        "d_model": d_model,
                                        "nhead": nhead,
                                        "num_layers": num_layers,
                                        "dim_ff": dim_ff,
                                        "n_mdn": 4,
                                    },
                                    "n_params": n_params,
                                    "step": opt_step,
                                    "episodes": generated_total,
                                    "best_val": val_met,
                                    "seed": seed,
                                },
                                ckpt_path,
                            )
                        mark = "*" if improved else " "
                        print(
                            f"[STEP {opt_step:4d}] ep={generated_total:6d}/{total_episodes} | {wall_s:5.1f}s | "
                            f"tr={tr_mean:.3f} val={val_met['nll_total']:.3f} "
                            f"(stop={val_met['nll_stop']:.2f} disc={val_met['nll_disc']:.2f} "
                            f"ptr={val_met['nll_ptr']:.2f} cont={val_met['nll_cont']:.2f}) | "
                            f"VRAM={peak_mb:.0f}MB {mark}",
                            flush=True,
                        )
                        model.train()
    finally:
        stop_ev.set()
        prod.join(timeout=5.0)

    # Final evaluation
    final_val = evaluate_episodes(model, val_eps, batch_size=batch_size, device=device)
    if final_val["nll_total"] < best_val:
        best_val = final_val["nll_total"]
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": {
                    "d_model": d_model,
                    "nhead": nhead,
                    "num_layers": num_layers,
                    "dim_ff": dim_ff,
                    "n_mdn": 4,
                },
                "n_params": n_params,
                "step": opt_step,
                "episodes": generated_total,
                "best_val": final_val,
                "seed": seed,
            },
            ckpt_path,
        )

    # Load best weights and fit single scalar MDN dispersion factor strictly on validation set (never test!)
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    model.eval()
    raw_triples = []
    for ep in val_eps:
        if ep["n_terms"] >= 1:
            t0 = ep["terms"][0]
            model.mdn_std_scale.fill_(1.0)
            c = model.slot0_conditionals(ep["feats"], t0, device=device)
            for di in (0, 1, 2):
                if t0["cont_mask"][di] > 0.5:
                    raw_triples.append((float(t0["cont"][di]), c["mdn_pi"], c["mdn_mu"][:, di], c["mdn_std"][:, di]))
    best_scale = 1.0
    best_gap = 1e9
    for sc in np.linspace(0.85, 1.55, 29):
        in90 = 0
        for x_val, pi, mu, sd in raw_triples:
            z = (x_val - mu) / np.maximum(sd * sc, 1e-6)
            u = float(np.sum(pi * 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))))
            if 0.05 <= u <= 0.95:
                in90 += 1
        cov = in90 / max(1, len(raw_triples))
        if abs(cov - 0.90) < best_gap:
            best_gap = abs(cov - 0.90)
            best_scale = float(sc)
    model.mdn_std_scale.fill_(best_scale)
    best_ckpt["model_state"] = model.state_dict()
    best_ckpt["mdn_std_scale"] = round(best_scale, 4)
    torch.save(best_ckpt, ckpt_path)
    print(f"[CAL-VAL] Fitted scalar mdn_std_scale={best_scale:.4f} on {len(raw_triples)} val targets (val 90% cov gap={best_gap*100:.2f}pp)", flush=True)

    summary = {
        "checkpoint": str(ckpt_path),
        "n_params": n_params,
        "device": device,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if device == "cuda" else 0.0,
        "total_episodes": generated_total,
        "total_opt_steps": opt_step,
        "wall_s": round(perf_counter() - t_start, 2),
        "init_val": init_val,
        "best_val_nll": round(best_val, 4),
        "final_val": final_val,
        "mdn_std_scale": round(best_scale, 4),
        "history": history,
    }
    log_path = OUT_DIR / "sbi_train_log.json"
    log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Best val NLL={best_val:.4f} | Saved {ckpt_path} and {log_path}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=24000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--d-model", type=int, default=160)
    ap.add_argument("--nhead", type=int, default=5)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dim-ff", type=int, default=448)
    ap.add_argument("--val-episodes", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    train(
        total_episodes=args.episodes,
        batch_size=args.batch_size,
        accum_steps=args.accum,
        lr=args.lr,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.layers,
        dim_ff=args.dim_ff,
        val_episodes=args.val_episodes,
        seed=args.seed,
    )
