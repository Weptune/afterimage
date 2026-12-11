"""Train three matched Round 3 comparator baselines on GPU without modifying locked files.

Models trained on the EXACT same 5-seed datasets (runs/replication-20261208/s<seed>/data),
MixedSelectiveWindows curriculum, 35% partial mismatch, 35% corruptions, attn_logit_cap=8.0,
and 3,000 Adam updates (lr=5e-4, batch=12, seq=16, AMP):
  1. plain-nogate       : Plain causal Transformer (no confidence head, no attention gate).
  2. task-wholeframe    : Whole-frame gate with non-detached conf_head trained end-to-end by
                          task loss ONLY (no BCE loss forcing conf -> 1.0 on clean frames).
  3. fixed-heading-cone : Learned frame confidence + fixed deterministic +/-45 deg heading-cone
                          supersession s_kj = I[cos(dtheta_kj) > 0.7] from action odometry
                          (0 learned selector parameters).

All three models share each rendered MixedSelectiveWindows batch per seed to cut CPU raycasting
by 3x while preserving independent deterministic model initialization and RNG streams.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from afterimage.data import MixedSelectiveWindows
from afterimage.environment import Action
from afterimage.model import (
    State,
    WorldModel,
    _epistemic_v3_attn_bias,
    _relative_odometry_features,
    sequence_losses,
)
from afterimage.training import atomic_json, select_device


class TaskWholeFrameWorldModel(WorldModel):
    """Whole-frame gate whose conf_head is NOT detached and learns solely from task prediction loss."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Neutral init (sigmoid(0) = 0.5) so task gradients can freely raise or lower reset strength
        nn.init.constant_(self.conf_head[-1].bias, 0.0)

    def condition(self, observation, state):
        memory = state.memory
        code = self.encoder(observation)
        conf = torch.sigmoid(self.conf_head(code)).to(dtype=memory.dtype)  # NOT detached!
        if state.context is not None and state.context.shape[1] > 0:
            prev_imag = (state.context[:, -1, -1:] < 0.5).to(dtype=memory.dtype)
        else:
            prev_imag = torch.zeros_like(conf)
        decouple = prev_imag * conf
        mem_in = (1.0 - decouple) * memory
        z_post = self.posterior(torch.cat((code, mem_in), dim=-1))
        eff_w = prev_imag * conf + (1.0 - prev_imag)
        latent = eff_w * z_post + (1.0 - eff_w) * state.latent
        return State(
            mem_in,
            latent,
            self.view_memory.observe(state.views, observation) if self.view_memory else None,
            state.context,
            True,
            eff_w,
        )


class FixedHeadingConeWorldModel(WorldModel):
    """Learned frame confidence + deterministic +/-45 deg action-integrated heading cone (cos dtheta > 0.7)."""

    def transition(self, state, action):
        encoded = F.one_hot(action, len(Action)).to(state.latent.dtype)
        if self.source_tags and state.observed and state.obs_conf is not None:
            flag = state.obs_conf.to(device=state.latent.device, dtype=state.latent.dtype)
        else:
            flag_val = 1.0 if (self.source_tags and state.observed) else 0.0
            flag = state.latent.new_full((state.latent.shape[0], 1), flag_val)
        tok = torch.cat((state.latent, encoded, flag), dim=-1).unsqueeze(1)
        ctx = tok if (state.context is None or state.context.shape[1] == 0) else torch.cat((state.context, tok), dim=1)
        if ctx.shape[1] > self.context_window:
            ctx = ctx[:, -self.context_window:, :]
        h = self.token_in(ctx) + self.pos_emb[:, :ctx.shape[1], :]
        odom = _relative_odometry_features(ctx[:, :, self.latent:self.latent + len(Action)]).to(dtype=h.dtype)
        s_kj = (odom[..., 0] > 0.7).to(dtype=h.dtype)
        v3_bias = _epistemic_v3_attn_bias(ctx[:, :, -1], s_kj, alpha=self.epistemic_v3_alpha)
        for blk in self.dynamics:
            h = blk(h, attn_bias=v3_bias)
        h = self.ctx_norm(h)
        memory = torch.tanh(h[:, -1, :])
        return State(
            memory,
            self.prior(memory),
            self.view_memory.advance(state.views, action) if self.view_memory else None,
            ctx,
            False,
            None,
        )


def build_baseline_model(variant: str, model_cfg: dict) -> WorldModel:
    cfg = dict(model_cfg)
    if variant == "plain-nogate":
        cfg["epistemic_gate_v3"] = None
        return WorldModel(**cfg)
    if variant == "task-wholeframe":
        cfg["epistemic_gate_v3"] = "enc_conf"
        return TaskWholeFrameWorldModel(**cfg)
    if variant == "fixed-heading-cone":
        cfg["epistemic_gate_v3"] = "enc_conf"
        return FixedHeadingConeWorldModel(**cfg)
    raise ValueError(f"Unknown baseline variant: {variant!r}")


def load_baseline_checkpoint(path: str | Path, device: torch.device):
    snap = torch.load(path, map_location="cpu", weights_only=True)
    variant = snap.get("baseline_variant")
    if variant is None:
        model = WorldModel(**snap["config"]["model"])
    else:
        model = build_baseline_model(variant, snap["config"]["model"])
    model.load_state_dict(snap["model"])
    return model.to(device).eval(), snap


def train_seed(seed: int, variants: list[str], out_root: Path, device_name: str, updates: int = 3000) -> None:
    device = select_device(device_name)
    # Match exact Round 3 config from r3-selective-20261209/s<seed>
    ref_cfg = json.loads((Path(f"runs/r3-selective-20261209/s{seed}/sequence/training.json")).read_text(encoding="utf-8"))["config"]
    data_dir = Path(f"runs/replication-20261208/s{seed}/data")
    manifest_hash = sha256((data_dir / "manifest.json").read_bytes()).hexdigest()

    settings = dict(ref_cfg["training"])
    settings["updates"] = int(updates)
    train_ds = MixedSelectiveWindows(data_dir, "train", settings["sequence"])
    val_ds = MixedSelectiveWindows(data_dir, "validation", settings["sequence"])
    assert train_ds.manifest["seed"] == seed

    torch.use_deterministic_algorithms(True)
    amp = bool(settings["amp"] and device.type == "cuda")

    # Shared deterministic batch stream identical to afterimage/training.py
    sampling = np.random.default_rng(seed + 13)
    valid_rng = np.random.default_rng(seed + 17)
    valid_indices = [valid_rng.integers(len(val_ds), size=settings["batch"]) for _ in range(settings["validation_batches"])]

    runners = {}
    for v in variants:
        out_dir = out_root / v / f"s{seed}" / "sequence"
        final_pt = out_dir / f"step-{updates:06d}.pt"
        if final_pt.exists():
            print(f"[skip] {v} s{seed} already complete at {final_pt}", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        model = build_baseline_model(v, ref_cfg["model"]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=settings["lr"])
        scaler = torch.amp.GradScaler("cuda") if amp else None
        cfg_v = json.loads(json.dumps(ref_cfg))
        cfg_v["training"]["updates"] = updates
        if v == "plain-nogate":
            cfg_v["model"]["epistemic_gate_v3"] = None
        else:
            cfg_v["model"]["epistemic_gate_v3"] = "enc_conf"
        cfg_v["baseline_variant"] = v
        runtime = dict(
            torch=str(torch.__version__),
            python=platform.python_version(),
            cuda=torch.version.cuda,
            device=str(device),
            amp=amp,
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            parameters=sum(p.numel() for p in model.parameters()),
        )
        runners[v] = {
            "model": model,
            "opt": opt,
            "scaler": scaler,
            "out_dir": out_dir,
            "config": cfg_v,
            "runtime": runtime,
            "history": [],
            "train_conf_loss": (v == "fixed-heading-cone"),
            "corrupt_gen": torch.Generator(device=device).manual_seed(seed + 101),
        }

    if not runners:
        print(f"All requested variants for s{seed} already finished.")
        return

    # Pre-render the 8 fixed validation batches once so validation is instant
    val_batches = []
    for idx_arr in valid_indices:
        fr, ac = val_ds.batch(idx_arr)
        val_batches.append((
            torch.as_tensor(fr, device=device),
            torch.as_tensor(ac, dtype=torch.long, device=device),
        ))

    @torch.inference_mode()
    def eval_val(r):
        m = r["model"]
        m.eval()
        vals = []
        for fr_t, ac_t in val_batches:
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16):
                rec, pred = sequence_losses(
                    m, fr_t, ac_t, reset=False,
                    blind_steps=settings["blind_steps"],
                    recontact_steps=settings["recontact_steps"],
                    redark_steps=settings["redark_steps"],
                    corrupt_recontact_prob=0.0,
                    partial_mismatch_prob=0.0,
                    train_conf_loss=False,
                )
                tot = settings["reconstruction"] * rec + pred
            vals.append((float(tot), float(rec), float(pred)))
        m.train()
        return dict(zip(("loss", "reconstruction", "prediction"), np.mean(vals, axis=0).tolist()))

    begun = perf_counter()
    for v, r in runners.items():
        r["history"].append(dict(step=0, validation=eval_val(r)))

    for step in range(1, updates + 1):
        t0 = perf_counter()
        indices = sampling.integers(len(train_ds), size=settings["batch"])
        frames_np, actions_np = train_ds.batch(indices)
        frames_t = torch.as_tensor(frames_np, device=device)
        actions_t = torch.as_tensor(actions_np, dtype=torch.long, device=device)

        for v, r in runners.items():
            m, opt, scaler = r["model"], r["opt"], r["scaler"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16):
                rec, pred = sequence_losses(
                    m, frames_t, actions_t, reset=False,
                    blind_steps=settings["blind_steps"],
                    recontact_steps=settings["recontact_steps"],
                    redark_steps=settings["redark_steps"],
                    corrupt_recontact_prob=settings["corrupt_recontact_prob"],
                    partial_mismatch_prob=settings["partial_mismatch_prob"],
                    corrupt_generator=r["corrupt_gen"],
                    train_conf_loss=r["train_conf_loss"],
                )
                total = settings["reconstruction"] * rec + pred
            if not torch.isfinite(total):
                raise RuntimeError(f"Non-finite loss in {v} s{seed} at step {step}")
            if scaler is None:
                total.backward()
                grad = torch.nn.utils.clip_grad_norm_(m.parameters(), settings["clip"])
                opt.step()
            else:
                scaler.scale(total).backward()
                scaler.unscale_(opt)
                grad = torch.nn.utils.clip_grad_norm_(m.parameters(), settings["clip"])
                scaler.step(opt)
                scaler.update()

            elapsed = perf_counter() - begun
            row = dict(
                step=step,
                loss=float(total.detach()),
                reconstruction=float(rec.detach()),
                prediction=float(pred.detach()),
                gradient=float(grad) if torch.isfinite(grad) else None,
                elapsed_seconds=elapsed,
            )
            if step % 300 == 0 or step == updates:
                row["validation"] = eval_val(r)
                print(
                    f"[s{seed} {v:18s}] {step}/{updates} loss={row['loss']:.4f} "
                    f"val={row['validation']['loss']:.4f} elapsed={elapsed:.0f}s",
                    flush=True,
                )
            r["history"].append(row)

    # Save final step checkpoints + training.json
    for v, r in runners.items():
        path = r["out_dir"] / f"step-{updates:06d}.pt"
        snap = dict(
            schema=1,
            baseline_variant=v,
            step=updates,
            config=r["config"],
            regime="sequence",
            model=r["model"].state_dict(),
            manifest_sha256=manifest_hash,
            runtime=r["runtime"],
            elapsed_seconds=perf_counter() - begun,
        )
        tmp = path.with_suffix(".pt.tmp")
        torch.save(snap, tmp)
        tmp.replace(path)
        atomic_json(
            r["out_dir"] / "training.json",
            dict(
                baseline_variant=v,
                config=r["config"],
                regime="sequence",
                latest=path.name,
                runtime=r["runtime"],
                manifest_sha256=manifest_hash,
                elapsed_seconds=perf_counter() - begun,
                final_val=r["history"][-1].get("validation"),
            ),
        )
        print(f"Saved {path} (params={r['runtime']['parameters']})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variants", nargs="+", default=["plain-nogate", "task-wholeframe", "fixed-heading-cone"])
    ap.add_argument("--out", type=Path, default=Path("runs/dev32-baselines"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--updates", type=int, default=3000)
    args = ap.parse_args()
    train_seed(args.seed, args.variants, args.out, args.device, args.updates)


if __name__ == "__main__":
    main()
