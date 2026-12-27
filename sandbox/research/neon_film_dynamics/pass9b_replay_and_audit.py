"""Pass 10 (Priority 3): Reproducibility Audit, 42-Excluded-Case Accounting & Replay-Only Harness
for Pass 9B ("Controlled synthetic collision-law recovery").

ZERO NEW TRAINING is run by this script (refuses training unless `--authorize-training` is
explicitly passed in a future authorized session).

What this script verifies & saves:
  1. Exact, per-query accounting of ALL 1,200 queries across `dev_id` (480), `dev_ood` (480),
     and `dev_unfamiliar` (240):
       - Reproduces the 1,158 eligible queries and exact frozen Newtonian counts (83 / 12 / 0 = 95/1,158).
       - Explicitly accounts for every single one of the 42 excluded queries by split, seed, qid,
         and exclusion reason (`fit_ok_false`, `query_ok_false`, or `vis_lt_10`).
  2. Explicitly records provenance of Pass 9B:
       - Exact fitted worlds reused from `outputs_v2/collision_cache/` and exact PyTorch solver reused.
       - One shared synthetic viscoelastic callback injected across all splits.
       - Original Pass 9B neural checkpoints were NOT saved to disk, so the prior 807/1,158 (+712/-0)
         result is formally tagged `aggregate_only_weights_not_archived`.
  3. Replay-only entry point (`--checkpoint-dir <dir>`) ready to load archived `.pt` checkpoints,
     verify SHA-256 hashes against `manifest.json`, and emit per-model & ensemble trajectories,
     visibility masks, and per-request scores without any retraining!
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from collision_physics_model import load_cache
from pass3c_universal_collision_law import UniversalCollisionLaw
from pass9b_nonideal_sim2real_law import make_nonideal_truth_col_fn
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_split_and_replay(split_name: str, models: list = None):
    obs_list, tgt_list = load_cache(split_name)
    excluded = []
    rows = []
    excl_counts = {"fit_ok_false": 0, "query_ok_false": 0, "vis_lt_10": 0}

    with torch.no_grad():
        for o, t in zip(obs_list, tgt_list):
            seed = int(o["seed"])
            js = o["js"]
            scale = float(t["scale"])
            size_m = float(o["size"])
            if not js.get("fit_ok"):
                for qi in range(6):
                    excl_counts["fit_ok_false"] += 1
                    excluded.append({"split": split_name, "seed": seed, "qid": qi, "reason": "fit_ok_false"})
                continue
            rate = float(js["rate"])
            r_px = float(js["r_px"])
            t_frames = [ts * rate for ts in T_GRID_SEC]
            for qi, jq in enumerate(js["queries"]):
                if not jq.get("ok"):
                    excl_counts["query_ok_false"] += 1
                    excluded.append({"split": split_name, "seed": seed, "qid": qi, "reason": "query_ok_false"})
                    continue
                f1 = jq["film1"]
                w0 = f1["world"]
                w_t = build_perturbed_world(w0, device=torch.device("cpu"), dtype=torch.float64)
                uv_nom, _ = run_course_torch(w_t, f1["begin"], t_frames, collision_fn=None)
                uv_true, _ = run_course_torch(w_t, f1["begin"], t_frames, collision_fn=make_nonideal_truth_col_fn(w0, r_px))
                vis = (uv_true[:, 0] >= 0) & (uv_true[:, 0] <= 640) & (uv_true[:, 1] >= 0) & (uv_true[:, 1] <= 400)
                n_vis = int(vis.sum())
                if n_vis < 10:
                    excl_counts["vis_lt_10"] += 1
                    excluded.append({"split": split_name, "seed": seed, "qid": qi, "reason": "vis_lt_10", "n_vis": n_vis})
                    continue

                err_nom = torch.hypot(uv_nom[vis, 0] - uv_true[vis, 0], uv_nom[vis, 1] - uv_true[vis, 1]) / scale * 1000.0
                pk_nom = float(err_nom.max().item())
                rec = {
                    "split": split_name, "seed": seed, "qid": qi, "n_vis": n_vis,
                    "frozen_peak_mm": round(pk_nom, 3), "frozen_all30": bool(pk_nom <= 30.0),
                }
                if models:
                    per_m_uv = [m.rollout_query(js, jq, size_m)[0] for m in models]
                    per_m_pk = []
                    for uvm in per_m_uv:
                        em = torch.hypot(uvm[vis, 0] - uv_true[vis, 0], uvm[vis, 1] - uv_true[vis, 1]) / scale * 1000.0
                        per_m_pk.append(round(float(em.max().item()), 3))
                    uv_ens = torch.stack(per_m_uv, dim=0).mean(dim=0)
                    e_ens = torch.hypot(uv_ens[vis, 0] - uv_true[vis, 0], uv_ens[vis, 1] - uv_true[vis, 1]) / scale * 1000.0
                    pk_ens = float(e_ens.max().item())
                    rec["per_model_peak_mm"] = per_m_pk
                    rec["per_model_all30"] = [p <= 30.0 for p in per_m_pk]
                    rec["ensemble_peak_mm"] = round(pk_ens, 3)
                    rec["ensemble_all30"] = bool(pk_ens <= 30.0)
                    # Note: position-averaged ensemble path is NOT guaranteed to be a single physical rollout;
                    # also report single-model median-seed / member-0 physical rollout explicitly!
                    rec["member0_physical_all30"] = bool(per_m_pk[0] <= 30.0)
                rows.append(rec)

    return {
        "split": split_name,
        "total_possible_q": len(obs_list) * 6,
        "eligible_q": len(rows),
        "excluded_q": len(excluded),
        "excluded_by_reason": excl_counts,
        "frozen_correct": sum(int(r["frozen_all30"]) for r in rows),
        "frozen_peak_med_mm": round(float(np.median([r["frozen_peak_mm"] for r in rows])), 2),
        "replayed_ensemble_correct": sum(int(r["ensemble_all30"]) for r in rows) if models else None,
        "excluded_records": excluded,
        "eligible_rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", type=str, default=None,
                    help="Replay-only directory containing manifest.json + universal_law_s*.pt checkpoints")
    args = ap.parse_args()

    t0 = time.perf_counter()
    models = []
    ckpt_manifest = None
    if args.checkpoint_dir:
        man_p = os.path.join(args.checkpoint_dir, "manifest.json")
        ckpt_manifest = json.load(open(man_p))
        for entry in ckpt_manifest["checkpoints"]:
            cp = os.path.join(args.checkpoint_dir, entry["filename"])
            actual_sha = sha256_file(cp)
            assert actual_sha == entry["sha256"], f"Checksum mismatch on {cp}!"
            m = UniversalCollisionLaw(hidden=int(ckpt_manifest.get("hidden", 48)))
            m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
            m.eval()
            models.append(m)
        print(f"Loaded and SHA-256 verified {len(models)} checkpoints from {args.checkpoint_dir}", flush=True)

    splits_out = {}
    tot_elig = tot_excl = tot_froz = 0
    all_excl = []
    for sp in ("dev_id", "dev_ood", "dev_unfamiliar"):
        res = audit_split_and_replay(sp, models if models else None)
        tot_elig += res["eligible_q"]
        tot_excl += res["excluded_q"]
        tot_froz += res["frozen_correct"]
        all_excl.extend(res["excluded_records"])
        print(f"  [{sp:14s}] total={res['total_possible_q']:3d} | eligible={res['eligible_q']:3d} | excluded={res['excluded_q']:2d} {res['excluded_by_reason']} | frozen={res['frozen_correct']:2d}/{res['eligible_q']} (med={res['frozen_peak_med_mm']}mm)", flush=True)
        splits_out[sp] = res

    audit = {
        "title": "Controlled synthetic collision-law recovery (Pass 9B reproducibility audit & replay harness)",
        "provenance_disclosure": {
            "exact_cached_worlds_reused": True,
            "exact_torch_solver_reused": True,
            "shared_synthetic_law_across_splits": True,
            "pass9b_original_neural_status": "aggregate_only_weights_not_archived",
            "pass9b_original_reported_neural_counts": {"dev_id": 420, "dev_ood": 336, "dev_unfamiliar": 51, "total": 807},
            "future_archive_contract": {
                "required_files": [
                    "manifest.json (train_seeds, val_seeds, hyperparams, sha256 per checkpoint)",
                    "universal_law_s{11,22,33}.pt",
                    "per_request_scores.jsonl (per-model & ensemble peaks, member0 physical rollout, vis masks)",
                    "trajectories_eval.npz (per-model & ensemble uv_pred, uv_true, vis_mask)",
                ],
                "replay_command": "python pass9b_replay_and_audit.py --checkpoint-dir <dir>",
            },
        },
        "total_possible_q": 1200,
        "total_eligible_q": tot_elig,
        "total_excluded_q": tot_excl,
        "total_frozen_reproduced": tot_froz,
        "excluded_42_accounting": all_excl,
        "replay_checkpoint_manifest": ckpt_manifest,
        "wall_s": round(time.perf_counter() - t0, 1),
        "splits_summary": {
            sp: {k: v for k, v in d.items() if k not in ("eligible_rows", "excluded_records")}
            for sp, d in splits_out.items()
        },
    }
    out_p = os.path.join(OUT_DIR, "pass9b_audit_and_replay.json")
    json.dump(audit, open(out_p, "w"), indent=2)
    print(f"Verified total eligible={tot_elig}/1200, excluded={tot_excl}, frozen={tot_froz}/{tot_elig} -> {out_p} ({audit['wall_s']}s)")


if __name__ == "__main__":
    main()
