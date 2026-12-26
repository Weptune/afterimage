"""Pass 3C Iteration #2: Purely Local, Dimensionless `UniversalCollisionLaw` (~4K params).

Diagnosis from Iteration #1 (`CollisionPhysicsNet`, 185K params):
  Allowing a large scene-level Transformer to adjust surface geometry (d_h, d_w, d_lo, d_hi)
  and global gravity/tilt (d_log_g, d_tilt) on cleanly fitted courses caused slight ID/unfamiliar
  overfitting (+2/-11 dev_id, +6/-2 dev_ood, +4/-17 dev_unfamiliar).

Iteration #2 Hypothesis (Surgical Physical Discipline):
  Freeze ALL surface geometry and global parameters at exact `learnFilm` values (0.00 mm drift
  before first bounce!). Train ONLY a tiny (~4.5K params), translation- and layout-invariant
  local collision impulse law operating strictly on dimensionless impact kinematics:
    x_hit = [
      |vn| / sqrt(g*r),       # impact Froude number (normal)
      vt / (|vn| + 0.2*v0),   # tangent-to-normal angle ratio
      spun / (|vn| + 0.2*v0), # spin-to-normal ratio
      (vt - spun) / (|vn| + 0.2*v0), # dimensionless contact slip!
      e_surf,                 # surface restitution
      drag_surf * 10.0,       # surface rolling drag
      grip_world,             # tangential grip
      turn_world,             # inertia (solid 0.4 vs hollow 0.667)
      slope_rad,              # surface angle
      is_tip,                 # tip collision indicator
      min(s_frac, 1 - s_frac),# normalized distance to plank edge
      r_m * 40.0,             # physical ball radius (captures MuJoCo solref/size coupling!)
    ]
  Predicts small, zero-initialized, speed-proportional impulse corrections:
    d_up    = 0.18 * |vn| * tanh(out[0])
    d_along = 0.18 * |vn| * tanh(out[1])
    d_spin  = 0.20 * |vn| * tanh(out[2])

Trained end-to-end through exact differentiable PyTorch `run_course_torch()` on `train`
(200 fit / 40 internal val, 3 seeds: 11, 22, 33) and evaluated on dev_id, dev_ood, dev_unfamiliar!
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from collision_physics_model import load_cache
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

KIN_DIM = 12


class UniversalCollisionLaw(nn.Module):
    """Tiny (~4.5K params), purely local, dimensionless collision-impulse residual law."""
    def __init__(self, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(KIN_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )
        # Exact zero init -> epoch 0 == exact frozen course-run.js!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def rollout_query(self, js: dict, jq: dict, size_m: float):
        f1 = jq["film1"]
        w0 = f1["world"]
        w_t = build_perturbed_world(w0, device=torch.device("cpu"), dtype=torch.float64)
        rate = float(js["rate"])
        r_px = max(1.0, float(js["r_px"]))
        g_mag = math.hypot(float(w0["g"][0]), float(w0["g"][1]))
        v0 = max(1e-3, math.sqrt(g_mag * r_px))  # dimensionless velocity scale sqrt(g*r) in px/frame!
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
            ]).to(torch.float32)
            out = self.net(kin).to(torch.float64)
            d_up = 0.18 * avn * torch.tanh(out[0])
            d_along = 0.18 * avn * torch.tanh(out[1])
            d_spin = 0.20 * avn * torch.tanh(out[2])
            return d_up, d_along, d_spin

        uv, events = run_course_torch(w_t, f1["begin"], t_frames, collision_fn=col_fn)
        return uv, events


@torch.no_grad()
def eval_law(net: UniversalCollisionLaw, obs_list: list, tgt_list: list):
    net.eval()
    N = len(obs_list) * 6
    f1_pass = np.zeros(N, bool)
    l_pass = np.zeros(N, bool)
    uv_all = np.zeros((N, 241, 2), dtype=np.float32)
    peaks = []
    ri = 0
    for o, t in zip(obs_list, tgt_list):
        js = o["js"]
        sc = float(t["scale"])
        sz = float(o["size"])
        for qi in range(6):
            if js.get("fit_ok") and js["queries"][qi].get("ok"):
                jq = js["queries"][qi]
                qt = t["queries"][qi]
                uv_true = np.array(qt["uv_true"], float)
                vis = np.array(qt["vis_true"], bool)
                f1_pass[ri] = score_uv_path(np.array(jq["film1"]["uv"], float), uv_true, vis, sc)["all_30mm"]
                uv_t, _ = net.rollout_query(js, jq, sz)
                uv_np = uv_t.numpy()
                uv_all[ri] = uv_np
                scl = score_uv_path(uv_np, uv_true, vis, sc)
                l_pass[ri] = scl["all_30mm"]
                peaks.append(scl["peak_m"] * 1000.0)
            ri += 1
    return {
        "correct": int(l_pass.sum()), "all30": round(float(l_pass.mean()), 4),
        "rescued": int(((~f1_pass) & l_pass).sum()), "broken": int((f1_pass & (~l_pass)).sum()),
        "peak_med_mm": round(float(np.median(peaks)), 2),
        "pass_vec": l_pass, "f1_vec": f1_pass, "uv_all": uv_all,
    }


def train_seed(seed: int, obs_fit: list, tgt_fit: list, obs_val: list, tgt_val: list,
               epochs: int = 8, max_q_per_ep: int = 360):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = UniversalCollisionLaw(hidden=48)

    # Collect train queries that have >= 1 hit (since law acts ONLY at impacts!)
    tr_queries = []
    for o, t in zip(obs_fit, tgt_fit):
        js = o["js"]
        if not js.get("fit_ok"):
            continue
        for qi, jq in enumerate(js["queries"]):
            if jq.get("ok") and len(jq["film1"]["hits"]) >= 1:
                tr_queries.append((js, jq, t["queries"][qi], float(t["scale"]), float(o["size"])))

    v0 = eval_law(net, obs_val, tgt_val)
    best_sc = (v0["all30"], -v0["peak_med_mm"])
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    best_ep = 0
    print(f"    [UniversalLaw s={seed} ep=0] val_all30={v0['all30']*100:.1f}% (+{v0['rescued']}/-{v0['broken']}, pk={v0['peak_med_mm']:.1f}mm)", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed + 505)

    for ep in range(1, epochs + 1):
        net.train()
        t_ep = time.perf_counter()
        perm = rng.permutation(len(tr_queries))[:max_q_per_ep]
        opt.zero_grad()
        b_loss = None
        b_cnt = 0
        ep_sum = 0.0
        ep_cnt = 0

        for qi_idx in perm:
            js, jq, qt, scale_m, size_m = tr_queries[qi_idx]
            uv_true = torch.tensor(qt["uv_true"], dtype=torch.float64)
            vis = torch.tensor(qt["vis_true"], dtype=torch.bool)
            if int(vis.sum()) < 5:
                continue
            try:
                uv_pred, _ = net.rollout_query(js, jq, size_m)
            except Exception:
                continue
            diff_m = torch.sqrt(((uv_pred[vis] - uv_true[vis]) ** 2).sum(dim=-1) + 1e-10) / scale_m
            diff_c = torch.clamp(diff_m, max=0.12)
            l_mean = F.smooth_l1_loss(diff_c, torch.zeros_like(diff_c), beta=0.01)
            k_top = min(12, int(diff_c.shape[0]))
            l_peak = torch.topk(diff_c, k=k_top).values.mean()
            loss_q = l_mean + 0.35 * l_peak
            if not torch.isfinite(loss_q):
                continue
            b_loss = loss_q if b_loss is None else (b_loss + loss_q)
            b_cnt += 1
            ep_sum += float(loss_q.detach())
            ep_cnt += 1
            if b_cnt >= 16:
                (b_loss / b_cnt).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                b_loss = None
                b_cnt = 0
        if b_cnt > 0 and b_loss is not None:
            (b_loss / b_cnt).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        sched.step()

        vm = eval_law(net, obs_val, tgt_val)
        sc_tup = (vm["all30"], -vm["peak_med_mm"])
        if sc_tup > best_sc:
            best_sc = sc_tup
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(
            f"    [UniversalLaw s={seed} ep={ep}/{epochs} {time.perf_counter()-t_ep:4.1f}s] "
            f"tr_loss={ep_sum/max(1,ep_cnt):.4f} | val_all30={vm['all30']*100:.1f}% (+{vm['rescued']}/-{vm['broken']}, pk={vm['peak_med_mm']:.1f}mm)",
            flush=True,
        )

    net.load_state_dict(best_state)
    ckpt = os.path.join(CKPT_DIR, f"universal_collision_law_s{seed}.pt")
    torch.save({"state_dict": best_state, "seed": seed, "best_ep": best_ep}, ckpt)
    return net, best_ep


def main():
    obs_tr, tgt_tr = load_cache("train")
    obs_id, tgt_id = load_cache("dev_id")
    obs_od, tgt_od = load_cache("dev_ood")
    obs_un, tgt_un = load_cache("dev_unfamiliar")

    obs_fit, tgt_fit = obs_tr[:200], tgt_tr[:200]
    obs_val, tgt_val = obs_tr[200:], tgt_tr[200:]
    eval_splits = [("dev_id", obs_id, tgt_id), ("dev_ood", obs_od, tgt_od), ("dev_unfamiliar", obs_un, tgt_un)]

    print(f"=== Pass 3C Iteration #2: UniversalCollisionLaw ({sum(p.numel() for p in UniversalCollisionLaw().parameters()):,} params) ===", flush=True)
    res = {"params": sum(p.numel() for p in UniversalCollisionLaw().parameters()), "seeds": [], "ensemble": {}}
    uv_by_sp = {sp: [] for sp, _, _ in eval_splits}

    for s in (11, 22, 33):
        net, best_ep = train_seed(s, obs_fit, tgt_fit, obs_val, tgt_val, epochs=8, max_q_per_ep=360)
        row = {"seed": s, "best_ep": best_ep, "splits": {}}
        for sp, ob, tg in eval_splits:
            m = eval_law(net, ob, tg)
            uv_by_sp[sp].append(m["uv_all"])
            row["splits"][sp] = {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
            print(f"  ==> [UniversalLaw s={s} ep={best_ep} | {sp:14s}] all30={m['all30']*100:.1f}% (+{m['rescued']}/-{m['broken']}, pk={m['peak_med_mm']:.1f}mm)", flush=True)
        res["seeds"].append(row)

    for sp, ob, tg in eval_splits:
        uv_ens = np.mean(uv_by_sp[sp], axis=0)
        N = len(ob) * 6
        f1_p = np.zeros(N, bool)
        en_p = np.zeros(N, bool)
        pks = []
        ri = 0
        for o, t in zip(ob, tg):
            js = o["js"]
            sc = float(t["scale"])
            for qi in range(6):
                if js.get("fit_ok") and js["queries"][qi].get("ok"):
                    jq = js["queries"][qi]
                    qt = t["queries"][qi]
                    uv_t, vis = np.array(qt["uv_true"], float), np.array(qt["vis_true"], bool)
                    f1_p[ri] = score_uv_path(np.array(jq["film1"]["uv"], float), uv_t, vis, sc)["all_30mm"]
                    sce = score_uv_path(uv_ens[ri], uv_t, vis, sc)
                    en_p[ri] = sce["all_30mm"]
                    pks.append(sce["peak_m"] * 1000.0)
                ri += 1
        res["ensemble"][sp] = {
            "f1_correct": int(f1_p.sum()), "f1_all30": round(float(f1_p.mean()), 4),
            "ens_correct": int(en_p.sum()), "ens_all30": round(float(en_p.mean()), 4),
            "rescued": int(((~f1_p) & en_p).sum()), "broken": int((f1_p & (~en_p)).sum()),
            "peak_med_mm": round(float(np.median(pks)), 2),
        }
        e = res["ensemble"][sp]
        print(f"  [ENSEMBLE UniversalLaw | {sp:14s}] f1={e['f1_all30']*100:.1f}% -> {e['ens_all30']*100:.1f}% (+{e['rescued']}/-{e['broken']}, pk={e['peak_med_mm']:.1f}mm)", flush=True)

    out_path = os.path.join(OUT_DIR, "pass3c_universal_collision_law.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
