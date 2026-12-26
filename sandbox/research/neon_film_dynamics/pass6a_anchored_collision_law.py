"""Pass 6A: Demo-1-Anchored Viscoelastic & Neural Collision Laws (Strictly Demo-1 Observable!).

Physical discovery motivating this experiment:
  Across 639 clean MuJoCo bounces (60 train courses), effective restitution follows:
    e_eff = 0.1062 + 0.8694*e_nom - 0.00544*(g_n/|vn|) + 0.0421*(|vt|/|vn|)   (R^2 = 0.911)
  with finite contact duration ~8.3 ms (med). Because `learnFilm()` fits constant `e_fit`
  at Demo 1's impact speed |vn_1|, any unanchored collision residual double-counts Demo 1's
  offset and fights `e_fit`.

Solution — Demo-1 Anchoring (Zero Double-Counting, Zero Unknown Scale `px` Needed!):
  Notice that in pixel/frame units, (g_n / |vn|) * rate == g_n_m_s2 / |vn_m_s| (exact 1/sec,
  camera scale `px` cancels identically!). For every surface `s` that bounced in Demo 1
  (99.2%–100% coverage in observable `raw_surface_evidence[s].raw_bounce`), anchoring:
    e_eff(s; impact_q) = e_fit_s + [f(impact_q) - f(impact_demo1_on_s)]
  guarantees IDENTICALLY ZERO shift at Demo 1's impact regime while predicting exact speed-,
  angle-, and slip-dependent shifts on counterfactual velocities and multi-bounce cascades!

Compares 3 models trained end-to-end through exact differentiable `run_course_torch()` on
`train` (200 fit / 40 internal val) and evaluated on `dev_id`, `dev_ood`, `dev_unfamiliar`:
  1. AnchoredPhys6      : 6 interpretable physical parameters (no dwell)
  2. AnchoredPhys7Dwell : 7 physical parameters (+ differentiable contact dwell tau_ms)
  3. AnchoredNeuralLaw  : ~3.8K-param Demo-1-anchored neural delta-law (3 seeds + ensemble)
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from collision_physics_model import load_cache
from pass3c_combined_eval import clustered_ci
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)


def get_demo1_anchor(js: dict, w0: dict, s_idx: int):
    """Extract strictly observable Demo-1 impact anchor (vn_1, vt_1, gn_px) for surface s_idx."""
    evs = js.get("raw_surface_evidence", [])
    if s_idx >= len(evs):
        return None
    rb = evs[s_idx].get("raw_bounce")
    if not rb:
        return None
    vn1 = abs(float(rb.get("vn_in", 0.0)))
    vt1 = float(rb.get("vt_in", 0.0))
    if vn1 < 0.35:
        return None
    return vn1, vt1


class AnchoredPhysLaw(nn.Module):
    """6- or 7-parameter physically-grounded Demo-1-anchored viscoelastic & slip law."""
    def __init__(self, use_dwell: bool = False):
        super().__init__()
        self.use_dwell = use_dwell
        # All initialized at 0.0 -> epoch 0 == exact frozen course-run.js!
        self.a_gn = nn.Parameter(torch.zeros(()))      # coef on (gn_rate/|vn_q| - gn_rate/|vn_1|)
        self.a_gn_e = nn.Parameter(torch.zeros(()))    # interaction with (e - 0.5)
        self.a_ang = nn.Parameter(torch.zeros(()))     # coef on (|vt_q|/|vn_q| - |vt_1|/|vn_1|)
        self.a_unanch_gn = nn.Parameter(torch.zeros(()))  # fallback for un-bounced surfaces
        self.a_vt_slip = nn.Parameter(torch.zeros(())) # tangential slip impulse correction
        self.a_sp_slip = nn.Parameter(torch.zeros(())) # spin transfer impulse correction
        if use_dwell:
            self.raw_tau_ms = nn.Parameter(torch.tensor(-4.0))  # sigmoid(-4)*12 ~ 0.2 ms start

    def rollout_query(self, js: dict, jq: dict, size_m: float):
        f1 = jq["film1"]
        w0 = f1["world"]
        w_t = build_perturbed_world(w0, device=torch.device("cpu"), dtype=torch.float64)
        rate = float(js["rate"])
        r_px = max(1.0, float(js["r_px"]))
        gx, gy = float(w0["g"][0]), float(w0["g"][1])
        g_mag = math.hypot(gx, gy)
        v0 = max(1e-3, math.sqrt(g_mag * r_px))
        t_frames = [t * rate for t in T_GRID_SEC]

        # Precompute Demo-1 anchors per surface
        anchors = [get_demo1_anchor(js, w0, k) for k in range(len(w0["surfaces"]))]
        gn_list = [abs(gx * float(s["n"][0]) + gy * float(s["n"][1])) for s in w0["surfaces"]]

        tau_frames = None
        if self.use_dwell:
            tau_ms = 10.0 * torch.sigmoid(self.raw_tau_ms).to(torch.float64)
            tau_frames = tau_ms * (rate / 1000.0)

        def col_fn(hit_idx, s_idx, vn, vt, spun, is_tip, s_along, s_long):
            q = w_t["surfaces"][s_idx]
            avn = torch.abs(vn)
            gn = gn_list[s_idx]
            inv_q = torch.clamp((gn * rate) / (avn + 0.15 * v0), 0.0, 45.0)
            ang_q = torch.clamp(torch.abs(vt) / (avn + 0.2 * v0), 0.0, 4.0)
            anc = anchors[s_idx]
            if anc is not None and not is_tip:
                vn1, vt1 = anc
                inv_1 = min(45.0, (gn * rate) / (vn1 + 0.15 * v0))
                ang_1 = min(4.0, abs(vt1) / (vn1 + 0.2 * v0))
                d_inv = torch.clamp(inv_q - inv_1, -35.0, 35.0)
                d_ang = torch.clamp(ang_q - ang_1, -3.0, 3.0)
                de = (
                    0.015 * torch.tanh(self.a_gn).to(torch.float64) * d_inv
                    + 0.015 * torch.tanh(self.a_gn_e).to(torch.float64) * d_inv * (q["e"] - 0.5)
                    + 0.08 * torch.tanh(self.a_ang).to(torch.float64) * d_ang
                )
            else:
                # Reference inv_speed ~ 4.5 (typical 2.2 m/s bounce)
                de = 0.010 * torch.tanh(self.a_unanch_gn).to(torch.float64) * torch.clamp(inv_q - 4.5, -20.0, 25.0)

            de = torch.clamp(de, -0.25, 0.25)
            d_up = avn * de
            slip = vt - spun
            d_along = 0.15 * torch.tanh(self.a_vt_slip).to(torch.float64) * slip
            d_spin = 0.20 * torch.tanh(self.a_sp_slip).to(torch.float64) * slip
            if tau_frames is not None:
                return d_up, d_along, d_spin, tau_frames
            return d_up, d_along, d_spin

        return run_course_torch(w_t, f1["begin"], t_frames, collision_fn=col_fn)


class AnchoredNeuralLaw(nn.Module):
    """Demo-1-Anchored Neural Delta-Collision Law (~3.8K params).
    Predicts f_theta(phi(impact_q)) - f_theta(phi(impact_demo1_on_s)) for normal restitution
    + bounded tangential/spin impulse refinement, guaranteeing 0.00 shift at Demo-1 kinematics!
    """
    def __init__(self, hidden: int = 48):
        super().__init__()
        self.in_dim = 11
        self.net_e = nn.Sequential(
            nn.Linear(self.in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.net_t = nn.Sequential(
            nn.Linear(self.in_dim + 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net_e[-1].weight)
        nn.init.zeros_(self.net_e[-1].bias)
        nn.init.zeros_(self.net_t[-1].weight)
        nn.init.zeros_(self.net_t[-1].bias)

    def rollout_query(self, js: dict, jq: dict, size_m: float):
        f1 = jq["film1"]
        w0 = f1["world"]
        w_t = build_perturbed_world(w0, device=torch.device("cpu"), dtype=torch.float64)
        rate = float(js["rate"])
        r_px = max(1.0, float(js["r_px"]))
        gx, gy = float(w0["g"][0]), float(w0["g"][1])
        g_mag = math.hypot(gx, gy)
        v0 = max(1e-3, math.sqrt(g_mag * r_px))
        r_m = 0.5 * float(size_m)
        turn_v = float(w0.get("turn", 0.4))
        grip_v = float(w0.get("grip", 0.6))
        t_frames = [t * rate for t in T_GRID_SEC]
        anchors = [get_demo1_anchor(js, w0, k) for k in range(len(w0["surfaces"]))]
        gn_list = [abs(gx * float(s["n"][0]) + gy * float(s["n"][1])) for s in w0["surfaces"]]

        def build_phi(avn_t, avt_t, gn_val, q_e, q_d, slope_rad, is_tip_f):
            inv_s = torch.clamp((gn_val * rate) / (avn_t + 0.15 * v0), 0.0, 45.0) / 10.0
            fr = torch.clamp(avn_t / v0, 0.0, 20.0) / 5.0
            ang = torch.clamp(avt_t / (avn_t + 0.2 * v0), 0.0, 4.0)
            log_vn = torch.log(torch.clamp(avn_t / v0, min=0.05, max=25.0))
            return torch.stack([
                inv_s, fr, ang, log_vn, q_e, q_d * 10.0,
                torch.tensor(grip_v, dtype=torch.float64),
                torch.tensor(turn_v, dtype=torch.float64),
                torch.tensor(slope_rad, dtype=torch.float64),
                torch.tensor(is_tip_f, dtype=torch.float64),
                torch.tensor(r_m * 40.0, dtype=torch.float64),
            ]).to(torch.float32)

        def col_fn(hit_idx, s_idx, vn, vt, spun, is_tip, s_along, s_long):
            q = w_t["surfaces"][s_idx]
            avn = torch.abs(vn)
            avt = torch.abs(vt)
            gn = gn_list[s_idx]
            slope_rad = math.atan2(-float(w0["surfaces"][s_idx]["t"][1]), float(w0["surfaces"][s_idx]["t"][0]))
            phi_q = build_phi(avn, avt, gn, q["e"], q["drag"], slope_rad, 1.0 if is_tip else 0.0)
            fe_q = self.net_e(phi_q).squeeze(-1).to(torch.float64)

            anc = anchors[s_idx]
            if anc is not None and not is_tip:
                vn1, vt1 = anc
                phi_1 = build_phi(
                    torch.tensor(vn1, dtype=torch.float64),
                    torch.tensor(abs(vt1), dtype=torch.float64),
                    gn, q["e"], q["drag"], slope_rad, 0.0,
                )
                fe_1 = self.net_e(phi_1).squeeze(-1).to(torch.float64)
                de = 0.22 * torch.tanh(fe_q - fe_1)
            else:
                de = torch.zeros((), dtype=torch.float64)

            d_up = avn * de
            denom = avn + 0.2 * v0
            slip_n = torch.clamp((vt - spun) / denom, -4.0, 4.0).to(torch.float32)
            vt_n = torch.clamp(vt / denom, -4.0, 4.0).to(torch.float32)
            phi_t = torch.cat([phi_q, torch.stack([vt_n, slip_n])])
            out_t = self.net_t(phi_t).to(torch.float64)
            d_along = 0.14 * avn * torch.tanh(out_t[0])
            d_spin = 0.18 * avn * torch.tanh(out_t[1])
            return d_up, d_along, d_spin

        return run_course_torch(w_t, f1["begin"], t_frames, collision_fn=col_fn)


@torch.no_grad()
def eval_model(model, obs_list, tgt_list):
    model.eval()
    N = len(obs_list) * 6
    f1_p = np.zeros(N, bool)
    m_p = np.zeros(N, bool)
    cidx = np.arange(N) // 6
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
                f1_p[ri] = score_uv_path(np.array(jq["film1"]["uv"], float), uv_true, vis, sc)["all_30mm"]
                uv_t, _ = model.rollout_query(js, jq, sz)
                uv_np = uv_t.numpy()
                uv_all[ri] = uv_np
                scl = score_uv_path(uv_np, uv_true, vis, sc)
                m_p[ri] = scl["all_30mm"]
                peaks.append(scl["peak_m"] * 1000.0)
            ri += 1
    ci = clustered_ci(m_p, f1_p, cidx)
    return {
        "correct": int(m_p.sum()), "f1_correct": int(f1_p.sum()), "total_q": N,
        "all30": round(float(m_p.mean()), 4), "f1_all30": round(float(f1_p.mean()), 4),
        "rescued": int(((~f1_p) & m_p).sum()), "broken": int((f1_p & (~m_p)).sum()),
        "peak_med_mm": round(float(np.median(peaks)), 2),
        "vs_f1": ci, "pass_vec": m_p, "f1_vec": f1_p, "uv_all": uv_all,
    }


def train_model(name: str, model: nn.Module, obs_fit, tgt_fit, obs_val, tgt_val,
                seed: int = 11, epochs: int = 8, lr: float = 1e-2, wd: float = 1e-3, max_q: int = 420):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_q = []
    for o, t in zip(obs_fit, tgt_fit):
        js = o["js"]
        if not js.get("fit_ok"):
            continue
        for qi, jq in enumerate(js["queries"]):
            if jq.get("ok") and len(jq["film1"]["hits"]) >= 1:
                tr_q.append((js, jq, t["queries"][qi], float(t["scale"]), float(o["size"])))

    v0 = eval_model(model, obs_val, tgt_val)
    best_sc = (v0["all30"], -v0["peak_med_mm"])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ep = 0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    rng = np.random.default_rng(seed + 909)

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = rng.permutation(len(tr_q))[:max_q]
        opt.zero_grad()
        b_loss, b_cnt, ep_s, ep_n = None, 0, 0.0, 0
        for idx in perm:
            js, jq, qt, sc, sz = tr_q[idx]
            uv_true = torch.tensor(qt["uv_true"], dtype=torch.float64)
            vis = torch.tensor(qt["vis_true"], dtype=torch.bool)
            if int(vis.sum()) < 5:
                continue
            try:
                uv_p, _ = model.rollout_query(js, jq, sz)
            except Exception:
                continue
            diff_m = torch.sqrt(((uv_p[vis] - uv_true[vis]) ** 2).sum(dim=-1) + 1e-10) / sc
            diff_c = torch.clamp(diff_m, max=0.14)
            l_mean = F.smooth_l1_loss(diff_c, torch.zeros_like(diff_c), beta=0.01)
            l_peak = torch.topk(diff_c, k=min(12, int(diff_c.shape[0]))).values.mean()
            loss_q = l_mean + 0.35 * l_peak
            if not torch.isfinite(loss_q):
                continue
            b_loss = loss_q if b_loss is None else (b_loss + loss_q)
            b_cnt += 1
            ep_s += float(loss_q.detach())
            ep_n += 1
            if b_cnt >= 16:
                (b_loss / b_cnt).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                b_loss, b_cnt = None, 0
        if b_cnt > 0 and b_loss is not None:
            (b_loss / b_cnt).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        sched.step()
        vm = eval_model(model, obs_val, tgt_val)
        sc_t = (vm["all30"], -vm["peak_med_mm"])
        if sc_t > best_sc:
            best_sc, best_ep = sc_t, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"    [{name} s={seed} ep={ep}/{epochs} {time.perf_counter()-t0:4.1f}s] tr={ep_s/max(1,ep_n):.4f} | val={vm['all30']*100:.1f}% (+{vm['rescued']}/-{vm['broken']}, pk={vm['peak_med_mm']:.1f}mm)", flush=True)

    model.load_state_dict(best_state)
    return model, best_ep


def main():
    obs_tr, tgt_tr = load_cache("train")
    obs_td, tgt_td = load_cache("train_diverse")
    obs_id, tgt_id = load_cache("dev_id")
    obs_od, tgt_od = load_cache("dev_ood")
    obs_un, tgt_un = load_cache("dev_unfamiliar")

    # Multi-domain training pool (200 ID + 80 diverse) / 60 internal val (40 ID + 20 diverse)
    obs_fit = obs_tr[:200] + obs_td[:80]
    tgt_fit = tgt_tr[:200] + tgt_td[:80]
    obs_val = obs_tr[200:] + obs_td[80:]
    tgt_val = tgt_tr[200:] + tgt_td[80:]
    eval_splits = [("dev_id", obs_id, tgt_id), ("dev_ood", obs_od, tgt_od), ("dev_unfamiliar", obs_un, tgt_un)]

    out = {"models": {}}

    # 1. AnchoredPhys6 (6 scalar physics params)
    print("\n=== Model 6A-1: AnchoredPhys6 (6 params, strictly Demo-1 anchored) ===", flush=True)
    m1 = AnchoredPhysLaw(use_dwell=False)
    m1, ep1 = train_model("Phys6", m1, obs_fit, tgt_fit, obs_val, tgt_val, seed=11, epochs=8, lr=4e-2, wd=1e-4)
    p1_params = {k: round(float(v.detach()), 4) for k, v in m1.named_parameters()}
    print("  Learned Phys6 params:", p1_params, flush=True)
    out["models"]["AnchoredPhys6"] = {"best_ep": ep1, "params": p1_params, "splits": {}}
    for sp, ob, tg in eval_splits:
        ev = eval_model(m1, ob, tg)
        out["models"]["AnchoredPhys6"]["splits"][sp] = {k: v for k, v in ev.items() if k not in ("pass_vec", "f1_vec", "uv_all")}
        print(f"  [Phys6 | {sp:14s}] f1={ev['f1_all30']*100:5.1f}% -> {ev['all30']*100:5.1f}% (+{ev['rescued']}/-{ev['broken']}) pk={ev['peak_med_mm']:.1f}mm CI={ev['vs_f1']['ci95_pp']}", flush=True)

    # 2. AnchoredPhys7Dwell (7 scalar physics params + finite contact dwell tau_ms)
    print("\n=== Model 6A-2: AnchoredPhys7Dwell (7 params + contact dwell tau_ms) ===", flush=True)
    m2 = AnchoredPhysLaw(use_dwell=True)
    m2, ep2 = train_model("Phys7Dwell", m2, obs_fit, tgt_fit, obs_val, tgt_val, seed=11, epochs=8, lr=4e-2, wd=1e-4)
    p2_params = {k: round(float(v.detach()), 4) for k, v in m2.named_parameters()}
    p2_params["tau_ms"] = round(float(10.0 * torch.sigmoid(m2.raw_tau_ms).detach()), 3)
    print("  Learned Phys7Dwell params:", p2_params, flush=True)
    out["models"]["AnchoredPhys7Dwell"] = {"best_ep": ep2, "params": p2_params, "splits": {}}
    for sp, ob, tg in eval_splits:
        ev = eval_model(m2, ob, tg)
        out["models"]["AnchoredPhys7Dwell"]["splits"][sp] = {k: v for k, v in ev.items() if k not in ("pass_vec", "f1_vec", "uv_all")}
        print(f"  [Phys7Dwell | {sp:14s}] f1={ev['f1_all30']*100:5.1f}% -> {ev['all30']*100:5.1f}% (+{ev['rescued']}/-{ev['broken']}) pk={ev['peak_med_mm']:.1f}mm CI={ev['vs_f1']['ci95_pp']}", flush=True)

    # 3. AnchoredNeuralLaw (3 seeds + ensemble)
    n_p = sum(p.numel() for p in AnchoredNeuralLaw().parameters())
    print(f"\n=== Model 6A-3: AnchoredNeuralLaw ({n_p:,} params, 3 seeds + ensemble) ===", flush=True)
    uv_by = {sp: [] for sp, _, _ in eval_splits}
    seed_rows = []
    for seed in (11, 22, 33):
        mn = AnchoredNeuralLaw(hidden=48)
        mn, epn = train_model("AncNeural", mn, obs_fit, tgt_fit, obs_val, tgt_val, seed=seed, epochs=8, lr=1.2e-3, wd=2e-3)
        torch.save({"state_dict": mn.state_dict(), "seed": seed, "best_ep": epn}, os.path.join(CKPT_DIR, f"anchored_neural_law_s{seed}.pt"))
        srec = {"seed": seed, "best_ep": epn, "splits": {}}
        for sp, ob, tg in eval_splits:
            ev = eval_model(mn, ob, tg)
            uv_by[sp].append(ev["uv_all"])
            srec["splits"][sp] = {k: v for k, v in ev.items() if k not in ("pass_vec", "f1_vec", "uv_all")}
            print(f"  [AncNeural s={seed} ep={epn} | {sp:14s}] {ev['all30']*100:5.1f}% (+{ev['rescued']}/-{ev['broken']}) pk={ev['peak_med_mm']:.1f}mm", flush=True)
        seed_rows.append(srec)

    ens_out = {}
    for sp, ob, tg in eval_splits:
        uv_ens = np.mean(np.stack(uv_by[sp], axis=0), axis=0)
        N = len(ob) * 6
        cidx = np.arange(N) // 6
        f1_p, e_p = np.zeros(N, bool), np.zeros(N, bool)
        peaks = []
        ri = 0
        for o, t in zip(ob, tg):
            js = o["js"]
            sc = float(t["scale"])
            for qi in range(6):
                if js.get("fit_ok") and js["queries"][qi].get("ok"):
                    uv_t = np.array(t["queries"][qi]["uv_true"], float)
                    vis = np.array(t["queries"][qi]["vis_true"], bool)
                    f1_p[ri] = score_uv_path(np.array(js["queries"][qi]["film1"]["uv"], float), uv_t, vis, sc)["all_30mm"]
                    scl = score_uv_path(uv_ens[ri], uv_t, vis, sc)
                    e_p[ri] = scl["all_30mm"]
                    peaks.append(scl["peak_m"] * 1000.0)
                ri += 1
        ci = clustered_ci(e_p, f1_p, cidx)
        ens_out[sp] = {
            "correct": int(e_p.sum()), "f1_correct": int(f1_p.sum()), "total_q": N,
            "all30": round(float(e_p.mean()), 4), "f1_all30": round(float(f1_p.mean()), 4),
            "rescued": int(((~f1_p) & e_p).sum()), "broken": int((f1_p & (~e_p)).sum()),
            "peak_med_mm": round(float(np.median(peaks)), 2), "vs_f1": ci,
        }
        print(f"  [ENSEMBLE AncNeural | {sp:14s}] f1={f1_p.mean()*100:5.1f}% -> {e_p.mean()*100:5.1f}% (+{ens_out[sp]['rescued']}/-{ens_out[sp]['broken']}) pk={ens_out[sp]['peak_med_mm']:.1f}mm CI={ci['ci95_pp']}", flush=True)

    out["models"]["AnchoredNeuralLaw"] = {"params": n_p, "seeds": seed_rows, "ensemble": ens_out}
    json.dump(out, open(os.path.join(OUT_DIR, "pass6a_anchored_collision_law.json"), "w"), indent=2)
    print("\nSaved outputs_v2/pass6a_anchored_collision_law.json", flush=True)


if __name__ == "__main__":
    main()
