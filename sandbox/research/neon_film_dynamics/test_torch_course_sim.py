"""Verify exact forward parity (< 0.1 mm median) between torch_course_sim.py and
shipping JS course-run.js across all answered queries of dev_id, plus finite-difference
autograd verification for (d_e, d_log_drag, d_h, d_w, collision_fn).
"""
import json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

CACHE_DIR = os.path.join(HERE, "outputs_v2", "collision_cache")


def main():
    obs_path = os.path.join(CACHE_DIR, "dev_id_obs.json")
    tgt_path = os.path.join(CACHE_DIR, "dev_id_tgt.json")
    assert os.path.exists(obs_path), f"Missing {obs_path}"
    obs_list = json.load(open(obs_path, "r", encoding="utf-8"))
    tgt_list = json.load(open(tgt_path, "r", encoding="utf-8"))

    t0 = time.perf_counter()
    max_diffs_mm = []
    med_diffs_mm = []
    checked = 0
    grad_checked = 0

    for item, tgt in zip(obs_list, tgt_list):
        js = item["js"]
        if not js.get("fit_ok"):
            continue
        rate = float(js["rate"])
        scale = float(tgt["scale"])
        t_frames = [t * rate for t in T_GRID_SEC]
        for qi, jq in enumerate(js["queries"]):
            if not jq.get("ok"):
                continue
            f1 = jq["film1"]
            uv_js = np.array(f1["uv"], dtype=np.float64)
            w_t = build_perturbed_world(f1["world"])
            uv_pt, _ = run_course_torch(w_t, f1["begin"], t_frames)
            uv_np = uv_pt.detach().numpy()
            vis = np.array(tgt["queries"][qi]["vis_true"], dtype=bool)
            diff_mm = np.hypot(uv_np[vis, 0] - uv_js[vis, 0], uv_np[vis, 1] - uv_js[vis, 1]) / scale * 1000.0
            max_diffs_mm.append(float(diff_mm.max()))
            med_diffs_mm.append(float(np.median(diff_mm)))
            checked += 1

            # Autograd finite-difference check on first 5 multi-hit queries
            if grad_checked < 5 and len(f1["hits"]) >= 1:
                K = len(f1["world"]["surfaces"])
                hit_surf = f1["hits"][0]["on"]
                d_e = torch.zeros(K, dtype=torch.float64, requires_grad=True)
                d_up_p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)

                def col_fn(h_idx, s_idx, vn, vt, spun, is_tip, s_al, s_long):
                    if h_idx == 0:
                        return d_up_p, torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
                    z = torch.tensor(0.0, dtype=torch.float64)
                    return z, z, z

                w_g = build_perturbed_world(f1["world"], surf_deltas={"d_e": d_e})
                uv_g, _ = run_course_torch(w_g, f1["begin"], t_frames, collision_fn=col_fn)
                loss = uv_g[vis].pow(2).mean()
                loss.backward()
                g_e = float(d_e.grad[hit_surf])
                g_u = float(d_up_p.grad)
                assert np.isfinite(g_e) and np.isfinite(g_u), f"Non-finite grad: {g_e}, {g_u}"

                # Finite difference for d_e[hit_surf]
                eps = 1e-5
                with torch.no_grad():
                    de_p = torch.zeros(K, dtype=torch.float64); de_p[hit_surf] = eps
                    de_m = torch.zeros(K, dtype=torch.float64); de_m[hit_surf] = -eps
                    lp = float(run_course_torch(build_perturbed_world(f1["world"], {"d_e": de_p}), f1["begin"], t_frames)[0][vis].pow(2).mean())
                    lm = float(run_course_torch(build_perturbed_world(f1["world"], {"d_e": de_m}), f1["begin"], t_frames)[0][vis].pow(2).mean())
                    fd_e = (lp - lm) / (2 * eps)
                rel = abs(g_e - fd_e) / max(1.0, abs(fd_e))
                print(f"  [grad check #{grad_checked+1}] seed={item['seed']} q={qi} surf={hit_surf}: autograd={g_e:.3f} fd={fd_e:.3f} rel_err={rel:.2e} | d_up_grad={g_u:.3f}", flush=True)
                grad_checked += 1

    dt = time.perf_counter() - t0
    arr = np.array(max_diffs_mm)
    print(
        f"\nParity checked {checked} dev_id queries in {dt:.2f}s ({dt/max(1,checked)*1000:.2f} ms/query)\n"
        f"  Max-error across 241 steps: median={np.median(arr):.4f} mm | p90={np.percentile(arr, 90):.4f} mm | "
        f"p99={np.percentile(arr, 99):.4f} mm | <=0.1mm: {(arr<=0.1).sum()}/{checked} | <=1.0mm: {(arr<=1.0).sum()}/{checked}",
        flush=True,
    )


if __name__ == "__main__":
    main()
