"""Pass 9B: Differentiable-Physics Sim-to-Real Proof-of-Concept on Non-Ideal Viscoelastic Contact Physics.

Scientific Question:
  On idealized rigid-body MuJoCo, shipping Newtonian `course-run.js` already matches ground truth
  to ~12 mm, leaving our 3,219-param differentiable-physics `UniversalCollisionLaw` with only
  +0.33 pp headroom across 1,200 queries.
  Does `UniversalCollisionLaw` get +0.33 pp because the architecture cannot learn contact physics
  through `torch_course_sim.py`, OR simply because idealized MuJoCo has virtually no 1-film
  collision residual?

Controlled Synthetic Sim-to-Real Stress Test (EXPLICITLY NOT real phone footage!):
  We evaluate the EXACT SAME 3,219-param `UniversalCollisionLaw` (trained ONLY from 2D trajectory
  supervision through `torch_course_sim.py` on 60 train courses, 3 seeds, ZERO access to the
  hidden contact formula) when true physics exhibits realistic non-Newtonian viscoelastic contact:
    1. Velocity-dependent Hertzian/Tabor hysteresis: faster impacts dissipate more normal energy
       than slow impacts (cannot be represented by any constant `e`!).
    2. Compliant tangential slip-spin coupling on impact.
  Evaluated zero-shot across ALL 1,200 held-out queries: `dev_id` (480q), `dev_ood` (480q),
  and `dev_unfamiliar` (240q: unseen 4-plank zigzags, steep rebounds, extreme contrasts)!
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from collision_physics_model import load_cache
from pass2_acquisition import course_bootstrap_ci
from pass3c_universal_collision_law import UniversalCollisionLaw
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")


def make_nonideal_truth_col_fn(w0: dict, r_px: float):
    """Hidden non-Newtonian viscoelastic contact law (ground truth ONLY — never shown to model!)."""
    g_mag = math.hypot(float(w0["g"][0]), float(w0["g"][1]))
    v0 = max(1e-3, math.sqrt(g_mag * max(1.0, r_px)))

    def true_col_fn(hit_idx, s_idx, vn, vt, spun, is_tip, s_along, s_long):
        avn = torch.abs(vn)
        froude = avn / v0
        # 1. Tabor/Hertzian velocity-dependent viscoelastic hysteresis:
        #    High-speed impacts lose extra normal rebound; gentle taps stay slightly livelier
        d_up = -0.15 * avn * torch.tanh(0.55 * (froude - 1.5))
        # 2. Compliant rubber/foam tangential slip damping + spin transfer
        slip = vt - spun
        d_along = -0.09 * torch.clamp(slip, -avn, avn)
        d_spin = 0.12 * torch.clamp(slip, -avn, avn)
        return d_up, d_along, d_spin

    return true_col_fn


def generate_nonideal_targets(obs_list: list, tgt_list: list):
    """Precompute frozen Newtonian predictions AND non-ideal viscoelastic ground-truth paths."""
    out = []
    with torch.no_grad():
        for o, t in zip(obs_list, tgt_list):
            js = o["js"]
            if not js.get("fit_ok"):
                continue
            scale = float(t["scale"])
            size_m = float(o["size"])
            rate = float(js["rate"])
            r_px = float(js["r_px"])
            t_frames = [ts * rate for ts in T_GRID_SEC]
            for qi, jq in enumerate(js["queries"]):
                if not jq.get("ok"):
                    continue
                f1 = jq["film1"]
                w0 = f1["world"]
                w_t = build_perturbed_world(w0, device=torch.device("cpu"), dtype=torch.float64)
                uv_nom, _ = run_course_torch(w_t, f1["begin"], t_frames, collision_fn=None)
                uv_true, _ = run_course_torch(w_t, f1["begin"], t_frames, collision_fn=make_nonideal_truth_col_fn(w0, r_px))
                vis = (uv_true[:, 0] >= 0) & (uv_true[:, 0] <= 640) & (uv_true[:, 1] >= 0) & (uv_true[:, 1] <= 400)
                if int(vis.sum()) < 10:
                    continue
                err_nom = torch.hypot(uv_nom[vis, 0] - uv_true[vis, 0], uv_nom[vis, 1] - uv_true[vis, 1]) / scale * 1000.0
                out.append({
                    "seed": int(o["seed"]), "qi": qi, "js": js, "jq": jq,
                    "size_m": size_m, "scale": scale,
                    "uv_true": uv_true.detach(), "vis": vis.detach(),
                    "nom_peak_mm": float(err_nom.max().item()),
                    "nom_all30": bool(err_nom.max().item() <= 30.0),
                })
    return out


def eval_models(models: list, dataset: list):
    """Evaluate single model or ensemble average of predicted paths against non-ideal truth."""
    N = len(dataset)
    seeds = np.array([d["seed"] for d in dataset])
    # Map unique seeds to contiguous cluster IDs
    uniq = {s: i for i, s in enumerate(sorted(set(seeds.tolist())))}
    cidx = np.array([uniq[s] for s in seeds])
    nom_ok = np.array([d["nom_all30"] for d in dataset], dtype=bool)
    nom_pks = np.array([d["nom_peak_mm"] for d in dataset], dtype=float)
    pred_ok = np.zeros(N, dtype=bool)
    pred_pks = np.zeros(N, dtype=float)
    with torch.no_grad():
        for i, d in enumerate(dataset):
            uvs = [m.rollout_query(d["js"], d["jq"], d["size_m"])[0] for m in models]
            uv_ens = torch.stack(uvs, dim=0).mean(dim=0)
            vis = d["vis"]
            err_mm = torch.hypot(uv_ens[vis, 0] - d["uv_true"][vis, 0], uv_ens[vis, 1] - d["uv_true"][vis, 1]) / d["scale"] * 1000.0
            pk = float(err_mm.max().item())
            pred_pks[i] = pk
            pred_ok[i] = pk <= 30.0
    return {
        "n_q": N,
        "frozen_all30": round(float(nom_ok.mean()), 4),
        "frozen_correct": int(nom_ok.sum()),
        "frozen_peak_med_mm": round(float(np.median(nom_pks)), 2),
        "learned_all30": round(float(pred_ok.mean()), 4),
        "learned_correct": int(pred_ok.sum()),
        "learned_peak_med_mm": round(float(np.median(pred_pks)), 2),
        "rescued": int((pred_ok & ~nom_ok).sum()),
        "broken": int((~pred_ok & nom_ok).sum()),
        "vs_frozen": course_bootstrap_ci(pred_ok, nom_ok, cidx),
    }


def main():
    t0 = time.perf_counter()
    print("Loading cached fitted worlds & generating non-ideal viscoelastic ground truth...", flush=True)
    tr_obs, tr_tgt = load_cache("train")
    tr_ds = generate_nonideal_targets(tr_obs[:60], tr_tgt[:60])        # 60 train courses (~350q)
    va_ds = generate_nonideal_targets(tr_obs[200:220], tr_tgt[200:220])  # 20 val courses (~115q)
    id_ds = generate_nonideal_targets(*load_cache("dev_id"))
    ood_ds = generate_nonideal_targets(*load_cache("dev_ood"))
    unf_ds = generate_nonideal_targets(*load_cache("dev_unfamiliar"))
    print(f"Prepared train={len(tr_ds)} val={len(va_ds)} dev_id={len(id_ds)} dev_ood={len(ood_ds)} dev_unfamiliar={len(unf_ds)} in {time.perf_counter()-t0:.1f}s", flush=True)

    # Train 3 independent seeds of exact 3,219-param UniversalCollisionLaw end-to-end through torch_course_sim.py!
    seeds = [11, 22, 33]
    best_models = []
    per_seed_val = {}
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = UniversalCollisionLaw(hidden=48)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        best_val_loss = float("inf")
        best_state = None
        for ep in range(1, 13):
            model.train()
            order = np.random.permutation(len(tr_ds))
            opt.zero_grad()
            ep_loss = 0.0
            batch_cnt = 0
            for idx in order:
                d = tr_ds[int(idx)]
                uv, _ = model.rollout_query(d["js"], d["jq"], d["size_m"])
                vis = d["vis"]
                err_m = torch.hypot(uv[vis, 0] - d["uv_true"][vis, 0], uv[vis, 1] - d["uv_true"][vis, 1]) / d["scale"]
                loss = F.huber_loss(err_m, torch.zeros_like(err_m), delta=0.05)
                if torch.isfinite(loss):
                    (loss / 12.0).backward()
                    ep_loss += float(loss.item())
                    batch_cnt += 1
                if batch_cnt > 0 and batch_cnt % 12 == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
            if batch_cnt % 12 != 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()

            model.eval()
            v_losses = []
            with torch.no_grad():
                for d in va_ds:
                    uv, _ = model.rollout_query(d["js"], d["jq"], d["size_m"])
                    vis = d["vis"]
                    err_m = torch.hypot(uv[vis, 0] - d["uv_true"][vis, 0], uv[vis, 1] - d["uv_true"][vis, 1]) / d["scale"]
                    v_losses.append(float(F.huber_loss(err_m, torch.zeros_like(err_m), delta=0.05).item()))
            v_mean = float(np.mean(v_losses))
            if v_mean < best_val_loss:
                best_val_loss = v_mean
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if ep in (1, 4, 8, 12):
                print(f"  [seed {sd}] ep={ep:2d} train_huber={ep_loss/max(1,batch_cnt):.5f} val_huber={v_mean:.5f}", flush=True)

        model.load_state_dict(best_state)
        model.eval()
        best_models.append(model)
        per_seed_val[str(sd)] = round(best_val_loss, 6)

    out = {
        "architecture": "UniversalCollisionLaw(hidden=48)",
        "n_params": n_params,
        "train_courses": 60,
        "seeds": seeds,
        "per_seed_best_val_huber": per_seed_val,
        "note": "Controlled synthetic non-Newtonian viscoelastic contact stress test (NOT real phone footage).",
        "wall_s": round(time.perf_counter() - t0, 1),
        "splits": {},
    }
    for sname, ds in [("dev_id", id_ds), ("dev_ood", ood_ds), ("dev_unfamiliar", unf_ds)]:
        r_ens = eval_models(best_models, ds)
        r_seeds = [eval_models([m], ds)["learned_all30"] for m in best_models]
        r_ens["per_seed_all30"] = r_seeds
        out["splits"][sname] = r_ens
        print(f"\n=== SIM-TO-REAL NON-IDEAL VISCOELASTIC [{sname.upper()}] ({r_ens['n_q']}q) ===")
        print(f"  Frozen Newtonian : {r_ens['frozen_correct']:3d}/{r_ens['n_q']} ({100*r_ens['frozen_all30']:5.1f}%) | pk_med={r_ens['frozen_peak_med_mm']:5.1f}mm")
        print(f"  UniversalLaw 3.2K: {r_ens['learned_correct']:3d}/{r_ens['n_q']} ({100*r_ens['learned_all30']:5.1f}%) | pk_med={r_ens['learned_peak_med_mm']:5.1f}mm | +{r_ens['rescued']}/-{r_ens['broken']} | gain={100*r_ens['vs_frozen']['diff']:+5.2f}pp (CI [{100*r_ens['vs_frozen']['ci95'][0]:+.2f}, {100*r_ens['vs_frozen']['ci95'][1]:+.2f}])")
        print(f"  Per-seed all30   : {[round(100*v, 1) for v in r_seeds]}")

    out_p = os.path.join(OUT_DIR, "pass9b_nonideal_sim2real_law.json")
    json.dump(out, open(out_p, "w"), indent=2)
    print(f"\nSaved -> {out_p} ({out['wall_s']}s)")


if __name__ == "__main__":
    main()
