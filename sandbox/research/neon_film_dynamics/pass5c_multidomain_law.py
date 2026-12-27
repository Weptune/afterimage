"""Pass 5C: Multi-Domain Perspective-Aware `UniversalCollisionLaw-v2` (~3.5K params).

Tests the key remaining ML research hypothesis:
  In Pass 3C Iteration #2, `UniversalCollisionLaw` (3,219 params, trained ONLY on 200 gentle
  `course_id` courses) was the ONLY neural dynamics model with non-negative 3-seed performance
  across all 3 held-out splits (+0.42 pp dev_id, +0.42 pp dev_ood, +0.00 pp dev_unfamiliar).

Here we test whether:
  1. Adding 100 diverse multi-regime training courses (`train_diverse`, seeds 55000..55099,
     strictly disjoint from all dev/OOD/unfamiliar/reserved splits) covering wider camera angles,
     steeper slopes, broader ball sizes, and stronger material contrasts, AND
  2. Adding 2 spatial perspective features `(u_hit - 320)/320, (v_hit - 200)/200` (allowing the
     local collision law to learn perspective depth/foreshortening velocity bias across the frame)
unlocks a larger, practically meaningful held-out gain across dev_id, dev_ood, and dev_unfamiliar!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from collision_physics_model import load_cache
from pass3_collision_anatomy import run_extract_chunk
from pass3c_combined_eval import clustered_ci
from sim_courses import generate_one_course
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")
CACHE_DIR = os.path.join(OUT_DIR, "collision_cache")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

KIN_DIM_V2 = 14


def ensure_diverse_train_cache(n_courses: int = 100, start_seed: int = 55000):
    obs_p = os.path.join(CACHE_DIR, "train_diverse_obs.json")
    tgt_p = os.path.join(CACHE_DIR, "train_diverse_tgt.json")
    if os.path.exists(obs_p) and os.path.exists(tgt_p):
        return json.load(open(obs_p)), json.load(open(tgt_p))

    seeds = list(range(start_seed, start_seed + n_courses))
    print(f"Building train_diverse cache ({n_courses} multi-regime OOD-style courses, seeds {start_seed}..{start_seed+n_courses-1})...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        sim_out = list(pool.map(generate_one_course, [(s, "ood") for s in seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    cs = max(1, math.ceil(len(seeds) / 8))
    chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + cs]] for i in range(0, len(seeds), cs)]
    tmp_root = os.path.join(CACHE_DIR, "_tmp_train_diverse")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            js_rows = [r for ch in pool.map(lambda c: run_extract_chunk(c, tmp_root), chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in js_rows}

    obs_cache = [{"seed": s, "fps": obs_by[s]["fps"], "size": obs_by[s]["size"], "inside": obs_by[s]["inside"], "js": js_by[s]} for s in seeds]
    tgt_cache = [tgt_by[s] for s in seeds]
    json.dump(obs_cache, open(obs_p, "w"))
    json.dump(tgt_cache, open(tgt_p, "w"))
    print(f"Saved train_diverse cache ({sum(1 for x in obs_cache if x['js'].get('fit_ok'))}/{n_courses} fit_ok)", flush=True)
    return obs_cache, tgt_cache


class UniversalCollisionLawV2(nn.Module):
    """Compact (~3.5K params) dimensionless + perspective-aware local collision impulse law."""
    def __init__(self, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(KIN_DIM_V2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def rollout_query(self, js: dict, jq: dict, size_m: float):
        f1 = jq["film1"]
        w0 = f1["world"]
        w_t = build_perturbed_world(w0, device=torch.device("cpu"), dtype=torch.float64)
        rate = float(js["rate"])
        r_px = max(1.0, float(js["r_px"]))
        g_mag = math.hypot(float(w0["g"][0]), float(w0["g"][1]))
        v0 = max(1e-3, math.sqrt(g_mag * r_px))
        r_m = 0.5 * float(size_m)
        t_frames = [t * rate for t in T_GRID_SEC]
        turn_v = float(w0.get("turn", 0.4))
        grip_v = float(w0.get("grip", 0.6))

        def col_fn(hit_idx, s_idx, vn, vt, spun, is_tip, s_along, s_long):
            q = w_t["surfaces"][s_idx]
            avn = torch.abs(vn)
            denom = avn + 0.2 * v0
            s_frac = torch.clamp(s_along / torch.clamp(s_long, min=1.0), 0.0, 1.0)
            edge_d = torch.minimum(s_frac, 1.0 - s_frac)
            slope_rad = math.atan2(-float(w0["surfaces"][s_idx]["t"][1]), float(w0["surfaces"][s_idx]["t"][0]))
            # Hit position in normalized camera frame (captures perspective foreshortening across frame!)
            p_hit = q["a"] + q["t"] * s_along
            u_norm = torch.clamp((p_hit[0] - 320.0) / 320.0, -1.5, 1.5)
            v_norm = torch.clamp((p_hit[1] - 200.0) / 200.0, -1.5, 1.5)
            kin = torch.stack([
                torch.clamp(avn / v0, 0.0, 20.0) / 5.0,
                torch.clamp(vt / denom, -4.0, 4.0),
                torch.clamp(spun / denom, -4.0, 4.0),
                torch.clamp((vt - spun) / denom, -4.0, 4.0),
                q["e"],
                q["drag"] * 10.0,
                torch.tensor(grip_v, dtype=torch.float64),
                torch.tensor(turn_v, dtype=torch.float64),
                torch.tensor(slope_rad, dtype=torch.float64),
                torch.tensor(1.0 if is_tip else 0.0, dtype=torch.float64),
                edge_d,
                torch.tensor(r_m * 40.0, dtype=torch.float64),
                u_norm,
                v_norm,
            ]).to(torch.float32)
            out = self.net(kin).to(torch.float64)
            d_up = 0.20 * avn * torch.tanh(out[0])
            d_along = 0.20 * avn * torch.tanh(out[1])
            d_spin = 0.22 * avn * torch.tanh(out[2])
            return d_up, d_along, d_spin

        uv, events = run_course_torch(w_t, f1["begin"], t_frames, collision_fn=col_fn)
        return uv, events


@torch.no_grad()
def eval_v2(net, obs_list, tgt_list):
    net.eval()
    N = len(obs_list) * 6
    f1_p = np.zeros(N, bool)
    l_p = np.zeros(N, bool)
    uv_all = np.zeros((N, 241, 2), dtype=np.float32)
    pks = []
    ri = 0
    for o, t in zip(obs_list, tgt_list):
        js = o["js"]; sc = float(t["scale"]); sz = float(o["size"])
        for qi in range(6):
            if js.get("fit_ok") and js["queries"][qi].get("ok"):
                jq = js["queries"][qi]; qt = t["queries"][qi]
                uv_t, vis = np.array(qt["uv_true"], float), np.array(qt["vis_true"], bool)
                f1_p[ri] = score_uv_path(np.array(jq["film1"]["uv"], float), uv_t, vis, sc)["all_30mm"]
                uv_t_pred, _ = net.rollout_query(js, jq, sz)
                uv_np = uv_t_pred.numpy()
                uv_all[ri] = uv_np
                scl = score_uv_path(uv_np, uv_t, vis, sc)
                l_p[ri] = scl["all_30mm"]
                pks.append(scl["peak_m"] * 1000.0)
            ri += 1
    return {"correct": int(l_p.sum()), "all30": round(float(l_p.mean()), 4),
            "rescued": int(((~f1_p) & l_p).sum()), "broken": int((f1_p & (~l_p)).sum()),
            "peak_med_mm": round(float(np.median(pks)), 2), "uv_all": uv_all}


def train_seed(seed, obs_fit, tgt_fit, obs_val, tgt_val, epochs=8, max_q_per_ep=480):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = UniversalCollisionLawV2(hidden=48)
    tr_q = []
    for o, t in zip(obs_fit, tgt_fit):
        js = o["js"]
        if not js.get("fit_ok"): continue
        for qi, jq in enumerate(js["queries"]):
            if jq.get("ok") and len(jq["film1"]["hits"]) >= 1:
                tr_q.append((js, jq, t["queries"][qi], float(t["scale"]), float(o["size"])))

    v0 = eval_v2(net, obs_val, tgt_val)
    best_sc = (v0["all30"], -v0["peak_med_mm"])
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    best_ep = 0
    opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed + 808)

    for ep in range(1, epochs + 1):
        net.train()
        t_ep = time.perf_counter()
        perm = rng.permutation(len(tr_q))[:max_q_per_ep]
        opt.zero_grad()
        b_loss, b_cnt, ep_sum, ep_cnt = None, 0, 0.0, 0
        for idx in perm:
            js, jq, qt, scale_m, size_m = tr_q[idx]
            uv_t = torch.tensor(qt["uv_true"], dtype=torch.float64)
            vis = torch.tensor(qt["vis_true"], dtype=torch.bool)
            if int(vis.sum()) < 5: continue
            try:
                uv_p, _ = net.rollout_query(js, jq, size_m)
            except Exception:
                continue
            diff_m = torch.sqrt(((uv_p[vis] - uv_t[vis]) ** 2).sum(dim=-1) + 1e-10) / scale_m
            diff_c = torch.clamp(diff_m, max=0.14)
            l_q = F.smooth_l1_loss(diff_c, torch.zeros_like(diff_c), beta=0.01) + 0.35 * torch.topk(diff_c, k=min(12, int(diff_c.shape[0]))).values.mean()
            if not torch.isfinite(l_q): continue
            b_loss = l_q if b_loss is None else (b_loss + l_q)
            b_cnt += 1; ep_sum += float(l_q.detach()); ep_cnt += 1
            if b_cnt >= 16:
                (b_loss / b_cnt).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); opt.zero_grad(); b_loss, b_cnt = None, 0
        if b_cnt > 0 and b_loss is not None:
            (b_loss / b_cnt).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); opt.zero_grad()
        sched.step()
        vm = eval_v2(net, obs_val, tgt_val)
        sc_tup = (vm["all30"], -vm["peak_med_mm"])
        if sc_tup > best_sc:
            best_sc, best_ep = sc_tup, ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"    [LawV2 s={seed} ep={ep}/{epochs} {time.perf_counter()-t_ep:4.1f}s] tr={ep_sum/max(1,ep_cnt):.4f} | val={vm['all30']*100:.1f}% (+{vm['rescued']}/-{vm['broken']}, pk={vm['peak_med_mm']:.1f}mm)", flush=True)

    net.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "seed": seed, "best_ep": best_ep}, os.path.join(CKPT_DIR, f"universal_law_v2_s{seed}.pt"))
    return net, best_ep


def main():
    obs_tr, tgt_tr = load_cache("train")
    obs_div, tgt_div = ensure_diverse_train_cache(n_courses=100, start_seed=55000)
    obs_id, tgt_id = load_cache("dev_id")
    obs_od, tgt_od = load_cache("dev_ood")
    obs_un, tgt_un = load_cache("dev_unfamiliar")

    # 200 id + 80 diverse fit / 40 id + 20 diverse internal val (zero overlap with dev_id/dev_ood/dev_unfamiliar!)
    obs_fit = obs_tr[:200] + obs_div[:80]
    tgt_fit = tgt_tr[:200] + tgt_div[:80]
    obs_val = obs_tr[200:] + obs_div[80:]
    tgt_val = tgt_tr[200:] + tgt_div[80:]
    eval_splits = [("dev_id", obs_id, tgt_id), ("dev_ood", obs_od, tgt_od), ("dev_unfamiliar", obs_un, tgt_un)]

    n_p = sum(p.numel() for p in UniversalCollisionLawV2().parameters())
    print(f"=== Pass 5C: Multi-Domain Perspective-Aware UniversalCollisionLaw-v2 ({n_p:,} params, 280 fit / 60 val courses) ===", flush=True)
    res = {"params": n_p, "seeds": [], "ensemble": {}}
    uv_by_sp = {sp: [] for sp, _, _ in eval_splits}

    for s in (11, 22, 33):
        net, best_ep = train_seed(s, obs_fit, tgt_fit, obs_val, tgt_val, epochs=8, max_q_per_ep=480)
        row = {"seed": s, "best_ep": best_ep, "splits": {}}
        for sp, ob, tg in eval_splits:
            m = eval_v2(net, ob, tg)
            uv_by_sp[sp].append(m["uv_all"])
            row["splits"][sp] = {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
            print(f"  ==> [LawV2 s={s} ep={best_ep} | {sp:14s}] all30={m['all30']*100:.1f}% (+{m['rescued']}/-{m['broken']}, pk={m['peak_med_mm']:.1f}mm)", flush=True)
        res["seeds"].append(row)

    for sp, ob, tg in eval_splits:
        uv_ens = np.mean(uv_by_sp[sp], axis=0)
        N = len(ob) * 6; cidx = np.arange(N) // 6
        f1_p, en_p, pks = np.zeros(N, bool), np.zeros(N, bool), []
        ri = 0
        for o, t in zip(ob, tg):
            js = o["js"]; sc = float(t["scale"])
            for qi in range(6):
                if js.get("fit_ok") and js["queries"][qi].get("ok"):
                    jq = js["queries"][qi]; qt = t["queries"][qi]
                    uv_t, vis = np.array(qt["uv_true"], float), np.array(qt["vis_true"], bool)
                    f1_p[ri] = score_uv_path(np.array(jq["film1"]["uv"], float), uv_t, vis, sc)["all_30mm"]
                    sce = score_uv_path(uv_ens[ri], uv_t, vis, sc)
                    en_p[ri] = sce["all_30mm"]; pks.append(sce["peak_m"] * 1000.0)
                ri += 1
        res["ensemble"][sp] = {
            "f1_correct": int(f1_p.sum()), "f1_all30": round(float(f1_p.mean()), 4),
            "ens_correct": int(en_p.sum()), "ens_all30": round(float(en_p.mean()), 4),
            "rescued": int(((~f1_p) & en_p).sum()), "broken": int((f1_p & (~en_p)).sum()),
            "peak_med_mm": round(float(np.median(pks)), 2),
            "vs_f1": clustered_ci(en_p, f1_p, cidx),
        }
        e = res["ensemble"][sp]
        print(f"  [ENSEMBLE LawV2 | {sp:14s}] f1={e['f1_all30']*100:.1f}% -> {e['ens_all30']*100:.1f}% (+{e['rescued']}/-{e['broken']}, pk={e['peak_med_mm']:.1f}mm, CI={e['vs_f1']['ci95_pp']})", flush=True)

    json.dump(res, open(os.path.join(OUT_DIR, "pass5c_multidomain_law_v2.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
