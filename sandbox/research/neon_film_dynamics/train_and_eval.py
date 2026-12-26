"""Controlled 3-seed training, calibration, ablation, acquisition, and latency benchmark
for Neon Film Dynamics.

Strict split hygiene:
  - train (seeds 50000..50239): 200 fit-train + 40 internal-val courses (for early stopping)
  - cal   (seeds 65000..65059): 60 courses for Platt risk calibration & acquisition thresholds ONLY
  - dev_id (seeds 60000..60079): 80 untouched in-distribution evaluation courses
  - dev_ood (seeds 70000..70079): 80 untouched OOD generalization courses (4 planks, steep, extreme e/drag)
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from models import (
    AnalyticalResidualLinear,
    FilmDynamicsNet,
    TrainNorm,
    count_parameters,
    fit_platt_1d,
    pack_torch_batch,
    pred_xy_to_uv,
    T_GRID,
    T_HZ,
    T_STEPS,
)


def load_split(split_dir: str):
    with np.load(os.path.join(split_dir, "inputs.npz")) as d:
        inp = {k: d[k].copy() for k in d.files}
    with np.load(os.path.join(split_dir, "targets.npz")) as d:
        tgt = {k: d[k].copy() for k in d.files}
    with open(os.path.join(split_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return inp, tgt, meta


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 16), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------- Metrics & Clustered Bootstrap ----------------

def compute_trajectory_metrics(uv_pred: np.ndarray, inp: dict, tgt: dict):
    """Score predicted 640x400 pixel trajectories against independent MuJoCo ground truth.
    Returns per-query dict of arrays plus summary metrics (all-request and conditional).
    """
    N = len(inp["query_ok"])
    ok = inp["query_ok"]
    vis = tgt["vis"]
    uv_true = tgt["uv_true"]
    scale = tgt["scale"]

    all30 = np.zeros(N, dtype=bool)
    peak_m = np.full(N, np.nan, dtype=np.float64)
    mean_m = np.full(N, np.nan, dtype=np.float64)
    first_fail_t = np.zeros(N, dtype=np.float64)
    pre_peak = np.full(N, np.nan, dtype=np.float64)
    post_peak = np.full(N, np.nan, dtype=np.float64)
    hz_errs = {h: np.full(N, np.nan, dtype=np.float64) for h in (0.5, 1.0, 1.5, 2.0)}

    for i in np.flatnonzero(ok):
        v_idx = np.flatnonzero(vis[i])
        if len(v_idx) == 0:
            continue
        err = np.hypot(uv_pred[i, :, 0] - uv_true[i, :, 0], uv_pred[i, :, 1] - uv_true[i, :, 1]) / scale[i]
        ve = err[v_idx]
        pk = float(ve.max())
        mn = float(ve.mean())
        peak_m[i] = pk
        mean_m[i] = mn
        all30[i] = pk <= 0.03
        bad = np.flatnonzero(ve > 0.03)
        first_fail_t[i] = float(T_GRID[v_idx[bad[0]]]) if len(bad) > 0 else float(T_GRID[v_idx[-1]])

        t_hit = inp["nom_first_hit_t"][i]
        pre = vis[i] & (T_GRID < t_hit)
        post = vis[i] & (T_GRID >= t_hit)
        if pre.any():
            pre_peak[i] = float(err[pre].max())
        if post.any():
            post_peak[i] = float(err[post].max())
        for h in hz_errs:
            h_idx = int(round(h * T_HZ))
            if h_idx < T_STEPS and vis[i, h_idx]:
                hz_errs[h][i] = float(err[h_idx])

    valid_pk = peak_m[np.isfinite(peak_m)] * 1000.0
    valid_mn = mean_m[np.isfinite(mean_m)] * 1000.0
    start_m = inp["query_kind"] == 0
    moved_m = inp["query_kind"] == 1
    unt_m = ok & inp["nom_hit_untouched"]
    tch_m = ok & (~inp["nom_hit_untouched"])

    summary = {
        "n_queries": int(N),
        "n_answered": int(ok.sum()),
        "all30_rate": float(all30.mean()),
        "start_all30": float(all30[start_m].mean()),
        "moved_all30": float(all30[moved_m].mean()),
        "cond_all30": float(all30[ok].mean()) if ok.any() else 0.0,
        "touched_all30": float(all30[tch_m].mean()) if tch_m.any() else 0.0,
        "untouched_all30": float(all30[unt_m].mean()) if unt_m.any() else 0.0,
        "peak_med_mm": float(np.median(valid_pk)) if len(valid_pk) else float("nan"),
        "peak_mean_mm": float(np.mean(valid_pk)) if len(valid_pk) else float("nan"),
        "peak_p90_mm": float(np.percentile(valid_pk, 90)) if len(valid_pk) else float("nan"),
        "peak_p95_mm": float(np.percentile(valid_pk, 95)) if len(valid_pk) else float("nan"),
        "mean_med_mm": float(np.median(valid_mn)) if len(valid_mn) else float("nan"),
        "mean_p90_mm": float(np.percentile(valid_mn, 90)) if len(valid_mn) else float("nan"),
        "pre_contact_med_mm": float(np.nanmedian(pre_peak) * 1000.0) if np.isfinite(pre_peak).any() else float("nan"),
        "post_contact_med_mm": float(np.nanmedian(post_peak) * 1000.0) if np.isfinite(post_peak).any() else float("nan"),
        "mean_first_fail_s": float(first_fail_t[ok].mean()) if ok.any() else 0.0,
        "fixed_horizon_med_mm": {
            f"{h:.1f}s": float(np.nanmedian(hz_errs[h]) * 1000.0) if np.isfinite(hz_errs[h]).any() else float("nan")
            for h in (0.5, 1.0, 1.5, 2.0)
        },
    }
    return summary, {"all30": all30, "peak_m": peak_m, "mean_m": mean_m, "first_fail_t": first_fail_t}


def clustered_paired_ci(a: np.ndarray, b: np.ndarray, course_idx: np.ndarray, n_boot: int = 2000, seed: int = 123):
    """Paired difference (a - b) with 95% bootstrap CI clustered by base course."""
    courses = np.unique(course_idx)
    c_diffs = np.array([(a[course_idx == c].astype(float) - b[course_idx == c].astype(float)).mean() for c in courses])
    diff_mean = float(c_diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(courses), size=(n_boot, len(courses)))
    boot = c_diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": diff_mean, "ci95": [float(lo), float(hi)]}


def compute_risk_metrics(risk_prob: np.ndarray, fail_label: np.ndarray, mask: np.ndarray):
    """Compute AUROC, Brier score, 10-bin ECE, and accuracy-vs-coverage on answered queries."""
    p = np.clip(risk_prob[mask].astype(np.float64), 1e-6, 1.0 - 1e-6)
    y = fail_label[mask].astype(np.float64)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return {"auroc": float("nan"), "brier": float("nan"), "ece": float("nan"), "acc_at_cov": {}}
    brier = float(np.mean((p - y) ** 2))
    # Exact AUROC via Mann-Whitney U
    pos = p[y == 1.0]
    neg = p[y == 0.0]
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    auroc = float(cmp.mean())
    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for j in range(10):
        in_b = (p >= bins[j]) & (p < bins[j + 1] if j < 9 else p <= bins[j + 1])
        if in_b.any():
            ece += (in_b.sum() / len(p)) * abs(y[in_b].mean() - p[in_b].mean())
    # Accuracy vs coverage (accept lowest-risk fraction of queries)
    order = np.argsort(p)
    acc_cov = {}
    for cov in (0.5, 0.7, 0.8, 0.9, 1.0):
        k = max(1, int(round(cov * len(order))))
        acc_cov[f"{int(cov*100)}%"] = float(1.0 - y[order[:k]].mean())
    return {"auroc": auroc, "brier": brier, "ece": float(ece), "acc_at_cov": acc_cov}


# ---------------- Neural Training Loop ----------------

def train_one_neural(
    mode: str,
    seed: int,
    inp_tr: dict,
    tgt_tr: dict,
    norm: TrainNorm,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 48,
    lr: float = 1.5e-3,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    net = FilmDynamicsNet(mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    # Pre-pack train/val targets
    def get_targets(idx):
        vis = torch.tensor(tgt_tr["vis"][idx], dtype=torch.float32, device=device)
        res_y = torch.tensor(tgt_tr["res_xy_m"][idx], dtype=torch.float32, device=device)
        abs_y = torch.tensor(inp_tr["nom_xy"][idx] + tgt_tr["res_xy_m"][idx], dtype=torch.float32, device=device)
        cf = torch.tensor(inp_tr["contact_feats"][idx], dtype=torch.float32, device=device)
        # Contact proximity weight: 2.5x near contacts, 1.5x post-contact
        near_contact = ((cf[:, :, 1] < 0.25) | (cf[:, :, 2] < 0.25)).float()
        post_contact = (cf[:, :, 0] > 0.5).float()
        w_t = vis * (1.0 + 1.5 * near_contact + 0.5 * post_contact)
        y_f1_fail = torch.tensor((~tgt_tr["film1_all30"][idx]).astype(np.float32), device=device)
        y_gain = torch.tensor(
            (tgt_tr["film2_all30"][idx].astype(np.float32) - tgt_tr["film1_all30"][idx].astype(np.float32)),
            device=device,
        )
        # Per-step film1 violation target (used as warm-start; later blended with own error)
        f1_err_m = torch.hypot(res_y[:, :, 0], res_y[:, :, 1])
        y_step_fail = (f1_err_m > 0.03).float()
        return vis, (res_y if mode == "physics_residual" else abs_y), w_t, y_f1_fail, y_step_fail, y_gain

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 999)

    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(train_idx)
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s:s + batch_size]
            batch = pack_torch_batch(inp_tr, norm, b_idx, device)
            vis, y_pos, w_t, y_f1_fail, y_step_fail, y_gain = get_targets(b_idx)

            opt.zero_grad()
            out = net(batch)
            pred_xy = out["pred_xy"]
            # Clip huge unrecoverable outlier targets (>0.30m) in residual mode so untouched-surface
            # chaotic bounces don't destabilize gradients on learnable contacts!
            y_pos_fit = torch.clamp(y_pos, -0.30, 0.30) if mode == "physics_residual" else y_pos

            # 1) Contact-weighted Smooth-L1 trajectory loss (beta=15mm)
            elem = F.smooth_l1_loss(pred_xy, y_pos_fit, reduction="none", beta=0.015).mean(dim=-1)
            loss_traj = (elem * w_t).sum() / w_t.sum().clamp(min=1.0)

            # 2) Top-k peak-error loss (targets full-path <= 30mm objective directly)
            step_dist = torch.sqrt(((pred_xy - y_pos_fit) ** 2).sum(dim=-1) + 1e-8) * vis
            topk_vals, _ = torch.topk(step_dist, k=16, dim=-1)
            loss_peak = F.smooth_l1_loss(topk_vals, torch.zeros_like(topk_vals), beta=0.015)

            # 3) Temporal smoothness on predicted residual acceleration
            d2 = pred_xy[:, 2:] - 2.0 * pred_xy[:, 1:-1] + pred_xy[:, :-2]
            loss_smooth = (d2 ** 2).mean()

            # 4) Risk & per-step risk & 2nd-film gain losses
            with torch.no_grad():
                own_dist = torch.sqrt(((pred_xy.detach() - y_pos) ** 2).sum(dim=-1) + 1e-8)
                own_peak = (own_dist * vis).max(dim=-1).values
                y_own_fail = (own_peak > 0.03).float()
                y_own_step = (own_dist > 0.03).float()
            y_rk_target = y_own_fail if ep > 10 else y_f1_fail
            y_st_target = y_own_step if ep > 10 else y_step_fail
            loss_risk = F.binary_cross_entropy_with_logits(out["risk_logit"], y_rk_target)
            step_bce = F.binary_cross_entropy_with_logits(out["step_risk_logit"], y_st_target, reduction="none")
            loss_step_risk = (step_bce * vis).sum() / vis.sum().clamp(min=1.0)
            loss_val = F.smooth_l1_loss(out["value_pred"], y_gain, beta=0.25)

            loss = loss_traj + 0.35 * loss_peak + 0.05 * loss_smooth + 0.04 * loss_risk + 0.02 * loss_step_risk + 0.03 * loss_val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        # Evaluate on internal-val split (strictly inside train!)
        net.eval()
        with torch.no_grad():
            vb = pack_torch_batch(inp_tr, norm, val_idx, device)
            v_vis, v_ypos, v_wt, v_f1f, _, v_gain = get_targets(val_idx)
            vo = net(vb)
            v_ypos_fit = torch.clamp(v_ypos, -0.30, 0.30) if mode == "physics_residual" else v_ypos
            v_elem = F.smooth_l1_loss(vo["pred_xy"], v_ypos_fit, reduction="none", beta=0.015).mean(dim=-1)
            v_traj = (v_elem * v_wt).sum() / v_wt.sum().clamp(min=1.0)
            v_rk = F.binary_cross_entropy_with_logits(vo["risk_logit"], v_f1f)
            v_loss = float((v_traj + 0.03 * v_rk).item())
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    train_s = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else 0.0
    net.load_state_dict(best_state)
    net.eval()
    return net, {"best_epoch": best_epoch, "best_val_loss": best_val_loss, "train_s": train_s, "peak_vram_mb": peak_vram_mb}


@torch.no_grad()
def infer_neural(net: FilmDynamicsNet, inp: dict, norm: TrainNorm, device: torch.device,
                 shuffle_demo_seed: int = None, zero_correction: bool = False):
    N = len(inp["query_ok"])
    ok = np.flatnonzero(inp["query_ok"])
    uv_pred = inp["nom_uv"].copy()
    risk_logits = np.full((N,), 6.0, dtype=np.float32)  # fit failed -> high risk
    value_pred = np.zeros((N,), dtype=np.float32)
    step_risk_logits = np.full((N, T_STEPS), 6.0, dtype=np.float32)

    if len(ok) > 0:
        inp_use = inp
        if shuffle_demo_seed is not None:
            # Ablation: shuffle Demo 1 observation sequence across distinct valid courses
            inp_use = {k: v for k, v in inp.items()}
            d1 = inp["demo1_seq"].copy()
            courses = np.unique(inp["course_idx"][ok])
            rng = np.random.default_rng(shuffle_demo_seed)
            perm_c = courses.copy()
            rng.shuffle(perm_c)
            # Ensure derangement where possible
            for j in range(len(courses)):
                if perm_c[j] == courses[j] and len(courses) > 1:
                    k = (j + 1) % len(courses)
                    perm_c[j], perm_c[k] = perm_c[k], perm_c[j]
            src_map = {}
            for c in courses:
                first_row = ok[inp["course_idx"][ok] == c][0]
                src_map[c] = inp["demo1_seq"][first_row]
            for c, c_src in zip(courses, perm_c):
                rows = ok[inp["course_idx"][ok] == c]
                d1[rows] = src_map[c_src]
            inp_use["demo1_seq"] = d1

        preds_xy = []
        rks, vals, st_rks = [], [], []
        for s in range(0, len(ok), 128):
            sl = ok[s:s + 128]
            out = net(pack_torch_batch(inp_use, norm, sl, device))
            pxy = out["pred_xy"].cpu().numpy()
            if zero_correction:
                pxy = np.zeros_like(pxy)
            preds_xy.append(pxy)
            rks.append(out["risk_logit"].cpu().numpy())
            vals.append(out["value_pred"].cpu().numpy())
            st_rks.append(out["step_risk_logit"].cpu().numpy())
        preds_xy = np.concatenate(preds_xy, axis=0)
        uv_pred[ok] = pred_xy_to_uv(preds_xy, inp, ok, net.mode)
        risk_logits[ok] = np.concatenate(rks, axis=0)
        value_pred[ok] = np.concatenate(vals, axis=0)
        step_risk_logits[ok] = np.concatenate(st_rks, axis=0)

    return {
        "uv_pred": uv_pred,
        "risk_logits": risk_logits,
        "step_risk_logits": step_risk_logits,
        "value_pred": value_pred,
    }


# ---------------- Secondary Question: Second-Film Acquisition ----------------

def evaluate_acquisition(
    inp_cal: dict,
    tgt_cal: dict,
    inp_ev: dict,
    tgt_ev: dict,
    scores_cal: dict,
    scores_ev: dict,
    f1_pass_ev: np.ndarray,
    f2_pass_ev: np.ndarray,
):
    """Compare second-film acquisition policies at session level (1 decision per base course,
    shared across all 6 queries of that course — charged once per course!).
    Thresholds for target budgets (25%, 50%, 75% acquisition = 1.25, 1.50, 1.75 films/course)
    are fitted strictly on `cal` and evaluated on `ev`.
    """
    c_cal = np.unique(inp_cal["course_idx"])
    c_ev = np.unique(inp_ev["course_idx"])
    n_ev = len(c_ev)

    def course_agg(score_q, inp, fn="mean"):
        out = {}
        for c in np.unique(inp["course_idx"]):
            m = inp["course_idx"] == c
            # If Demo 1 failed to fit, a 2nd film cannot fuse with it via learnSecond -> score -inf
            if not inp["fit_ok"][m].any():
                out[c] = -1e9
            else:
                v = score_q[m & inp["query_ok"]]
                out[c] = float(v.max() if fn == "max" else v.mean()) if len(v) else -1e9
        return out

    def eval_selected(selected_courses: set):
        pass_arr = np.where(np.isin(inp_ev["course_idx"], list(selected_courses)), f2_pass_ev, f1_pass_ev)
        # Charge 1.0 film for every course + 1.0 extra film for each selected course
        films_per_course = 1.0 + len(selected_courses) / n_ev
        return float(pass_arr.mean()), films_per_course, pass_arr

    always_one, _, arr_one = eval_selected(set())
    always_two, _, arr_two = eval_selected(set(c_ev.tolist()))

    # Hindsight oracle (diagnostic upper bound only!): acquire iff Film 2 strictly improves course
    oracle_gains = []
    for c in c_ev:
        m = inp_ev["course_idx"] == c
        gain = float(f2_pass_ev[m].sum() - f1_pass_ev[m].sum())
        oracle_gains.append((gain, c))
    oracle_gains.sort(reverse=True)

    policies = {}
    for frac in (0.25, 0.50, 0.75):
        tag = f"budget_{int(frac*100)}pct"
        policies[tag] = {}
        # Random budget-matched (100 draws)
        rng = np.random.default_rng(700 + int(frac * 100))
        k_rand = int(round(frac * n_ev))
        rand_accs = []
        for _ in range(100):
            pick = set(rng.choice(c_ev, size=k_rand, replace=False).tolist())
            acc, _, _ = eval_selected(pick)
            rand_accs.append(acc)
        policies[tag]["random_matched"] = {
            "all30": float(np.mean(rand_accs)),
            "std": float(np.std(rand_accs)),
            "films_per_course": 1.0 + k_rand / n_ev,
        }
        # Hindsight oracle at same budget (diagnostic only)
        k_or = sum(1 for g, _ in oracle_gains[:k_rand] if g > 0)
        or_pick = {c for _, c in oracle_gains[:k_or]}
        or_acc, or_f, _ = eval_selected(or_pick)
        policies[tag]["hindsight_oracle_diag"] = {"all30": or_acc, "films_per_course": or_f}

        for pname, (sc_cal, sc_ev, agg) in [
            ("heuristic_surefor", (scores_cal["heuristic"], scores_ev["heuristic"], "max")),
            ("nonneural_risk_acq", (scores_cal["nonneural_risk"], scores_ev["nonneural_risk"], "mean")),
            ("nonneural_value_acq", (scores_cal["nonneural_value"], scores_ev["nonneural_value"], "mean")),
            ("learned_risk_acq", (scores_cal["learned_risk"], scores_ev["learned_risk"], "mean")),
            ("learned_value_acq", (scores_cal["learned_value"], scores_ev["learned_value"], "mean")),
        ]:
            agg_cal = course_agg(sc_cal, inp_cal, agg)
            agg_ev = course_agg(sc_ev, inp_ev, agg)
            valid_cal_vals = np.array([v for v in agg_cal.values() if v > -1e8])
            thr = float(np.quantile(valid_cal_vals, 1.0 - frac)) if len(valid_cal_vals) else 0.0
            picked = {c for c, v in agg_ev.items() if v >= thr and v > -1e8}
            acc, fpc, arr = eval_selected(picked)
            ci_vs_one = clustered_paired_ci(arr, arr_one, inp_ev["course_idx"])
            ci_vs_two = clustered_paired_ci(arr, arr_two, inp_ev["course_idx"])
            policies[tag][pname] = {
                "all30": acc,
                "films_per_course": fpc,
                "saved_second_films_pct": round((1.0 - (fpc - 1.0)) * 100.0, 1),
                "vs_always_one": ci_vs_one,
                "vs_always_two": ci_vs_two,
            }

    return {
        "always_one": {"all30": always_one, "films_per_course": 1.0},
        "always_two_halfway": {"all30": always_two, "films_per_course": 2.0,
                               "vs_always_one": clustered_paired_ci(arr_two, arr_one, inp_ev["course_idx"])},
        "by_budget": policies,
    }


@torch.no_grad()
def benchmark_latency(net: FilmDynamicsNet, inp: dict, norm: TrainNorm):
    """Measure neural forward latency (batch=1 and batch=128) on CPU and CUDA separately."""
    ok = np.flatnonzero(inp["query_ok"])
    out = {}
    for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_name)
        m = net.to(dev).eval()
        out[dev_name] = {}
        for bs in (1, 128):
            idx = np.resize(ok, bs)
            b = pack_torch_batch(inp, norm, idx, dev)
            # Warmup
            for _ in range(5):
                _ = m(b)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            reps = 40 if bs == 1 else 15
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = m(b)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / reps
            out[dev_name][f"batch_{bs}_ms"] = round(dt_ms, 3)
            out[dev_name][f"batch_{bs}_per_query_ms"] = round(dt_ms / bs, 4)
    if torch.cuda.is_available():
        net.to(torch.device("cuda"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--seeds", type=str, default="11,22,33")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ckpt_dir = os.path.join(args.out, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    inp_tr, tgt_tr, meta_tr = load_split(os.path.join(args.data, "train"))
    inp_cal, tgt_cal, meta_cal = load_split(os.path.join(args.data, "cal"))
    inp_id, tgt_id, meta_id = load_split(os.path.join(args.data, "dev_id"))
    inp_ood, tgt_ood, meta_ood = load_split(os.path.join(args.data, "dev_ood"))

    # Train/internal-val split strictly inside train (by base course!)
    all_tr_courses = np.unique(inp_tr["course_idx"])
    rng_sp = np.random.default_rng(2026)
    shuffled_c = rng_sp.permutation(all_tr_courses)
    n_val_c = max(16, len(all_tr_courses) // 6)
    val_courses = set(shuffled_c[:n_val_c].tolist())
    fit_tr_idx = np.flatnonzero(inp_tr["query_ok"] & (~np.isin(inp_tr["course_idx"], list(val_courses))))
    val_tr_idx = np.flatnonzero(inp_tr["query_ok"] & (np.isin(inp_tr["course_idx"], list(val_courses))))

    print(f"Loaded splits | train={len(all_tr_courses)}c (fit={len(fit_tr_idx)}q, int_val={len(val_tr_idx)}q) "
          f"| cal={len(np.unique(inp_cal['course_idx']))}c | dev_id={len(np.unique(inp_id['course_idx']))}c "
          f"| dev_ood={len(np.unique(inp_ood['course_idx']))}c")

    # Fit train-only normalization strictly on fit_tr_idx!
    fit_tr_inp_mask = {k: v for k, v in inp_tr.items()}
    fit_tr_inp_mask["query_ok"] = np.zeros_like(inp_tr["query_ok"])
    fit_tr_inp_mask["query_ok"][fit_tr_idx] = True
    norm = TrainNorm.fit(fit_tr_inp_mask)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # ---------------- Method 1: Frozen Analytical ----------------
    res = {"device": str(device), "splits": {}, "seeds": [int(s) for s in args.seeds.split(",")], "checkpoints": {}}

    # Heuristic risk score from sureFor / ensemble spread (higher = riskier)
    def heuristic_risk_score(inp):
        in_f = inp["contact_feats"][:, :, 9] < 0.5
        nom_dur = np.maximum(0.05, in_f.sum(axis=1) / float(T_HZ))
        sure_gap = np.maximum(0.0, nom_dur - inp["sure_t"]) / nom_dur
        max_es = np.where(in_f, inp["ens_spread"], 0.0).max(axis=1)
        return (sure_gap + 2.0 * max_es + 0.5 * inp["sure_empty"].astype(np.float32) + 0.5 * inp["nom_hit_untouched"].astype(np.float32)).astype(np.float32)

    heur_cal_fn = fit_platt_1d(heuristic_risk_score(inp_cal)[inp_cal["query_ok"]], (~tgt_cal["film1_all30"][inp_cal["query_ok"]]).astype(np.float32))

    # ---------------- Method 2: Analytical + Non-Neural Linear Residual ----------------
    t_lin = time.perf_counter()
    lin_model = AnalyticalResidualLinear(alpha=150.0).fit(fit_tr_inp_mask, tgt_tr, inp_cal, tgt_cal)
    lin_fit_s = time.perf_counter() - t_lin
    print(f"Fitted AnalyticalResidualLinear in {lin_fit_s:.2f}s")

    # ---------------- Methods 3 & 4: DirectNeural and PhysicsResidualNeural (3 seeds) ----------------
    seeds = [int(s) for s in args.seeds.split(",")]
    trained_models = {"direct": [], "physics_residual": []}
    train_logs = {"direct": [], "physics_residual": []}

    for mode in ("direct", "physics_residual"):
        for sd in seeds:
            ckpt_path = os.path.join(ckpt_dir, f"{mode}_s{sd}.pt")
            if args.eval_only and os.path.exists(ckpt_path):
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                net = FilmDynamicsNet(mode).to(device).eval()
                net.load_state_dict(ck["state_dict"])
                info = ck["train_info"]
            else:
                net, info = train_one_neural(
                    mode, sd, inp_tr, tgt_tr, norm, fit_tr_idx, val_tr_idx, device, epochs=args.epochs
                )
                torch.save({
                    "mode": mode,
                    "seed": sd,
                    "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                    "norm": norm.state_dict(),
                    "params": count_parameters(net),
                    "train_info": info,
                }, ckpt_path)
            res["checkpoints"][f"{mode}_s{sd}"] = {
                "path": ckpt_path,
                "bytes": os.path.getsize(ckpt_path),
                "sha256": sha256_file(ckpt_path),
                "params": count_parameters(net),
                **info,
            }
            trained_models[mode].append(net)
            train_logs[mode].append(info)
            print(f"  {'Loaded' if args.eval_only else 'Trained'} {mode} seed={sd} | params={count_parameters(net):,} | "
                  f"best_ep={info['best_epoch']} val_loss={info['best_val_loss']:.5f} | "
                  f"time={info['train_s']:.1f}s vram={info['peak_vram_mb']:.0f}MB")

    # Latency benchmark (use first physics_residual model)
    res["latency"] = benchmark_latency(trained_models["physics_residual"][0], inp_id, norm)
    res["js_timing_dev_id"] = {
        "median_fit_ms": float(np.median([c["fit_ms"] for c in meta_id["courses"] if c["fit_ok"]])),
        "median_query_ms": float(np.median(inp_id["query_ms"][inp_id["query_ok"]])),
        "median_second_fit_ms": float(np.median([c["second_fit_ms"] for c in meta_id["courses"] if c["second_fit_ok"]])),
    }

    # ---------------- Evaluate All Methods on dev_id and dev_ood ----------------
    # Fit Platt calibrators for each neural seed strictly on `cal`
    cal_fns = {"direct": [], "physics_residual": []}
    cal_preds_pr = []
    for mode in ("direct", "physics_residual"):
        for net in trained_models[mode]:
            out_c = infer_neural(net, inp_cal, norm, device)
            # Calibrate risk against model's OWN 30mm failure on `cal`
            _, m_c = compute_trajectory_metrics(out_c["uv_pred"], inp_cal, tgt_cal)
            fn = fit_platt_1d(out_c["risk_logits"][inp_cal["query_ok"]], (~m_c["all30"][inp_cal["query_ok"]]).astype(np.float32))
            cal_fns[mode].append(fn)
            if mode == "physics_residual":
                cal_preds_pr.append(out_c)

    # Ensemble mean predictions on `cal` for acquisition calibration
    lin_cal = lin_model.predict(inp_cal)
    pr_cal_risk = np.mean([fn(o["risk_logits"]) for fn, o in zip(cal_fns["physics_residual"], cal_preds_pr)], axis=0)
    pr_cal_val = np.mean([o["value_pred"] for o in cal_preds_pr], axis=0)
    scores_cal = {
        "heuristic": heuristic_risk_score(inp_cal),
        "nonneural_risk": lin_cal["risk_prob"],
        "nonneural_value": lin_cal["exp_gain"],
        "learned_risk": pr_cal_risk,
        "learned_value": pr_cal_val,
    }

    # Store visualization bundle for dev_id (seed 0 predictions)
    vis_bundle = {}

    for sp_name, (inp_ev, tgt_ev, meta_ev) in [("dev_id", (inp_id, tgt_id, meta_id)), ("dev_ood", (inp_ood, tgt_ood, meta_ood))]:
        print(f"\n================ EVALUATION: {sp_name} ================")
        sp_out = {}

        # 1) Frozen analytical
        s_an, d_an = compute_trajectory_metrics(inp_ev["nom_uv"], inp_ev, tgt_ev)
        rk_an = compute_risk_metrics(heur_cal_fn(heuristic_risk_score(inp_ev)), ~d_an["all30"], inp_ev["query_ok"])
        sp_out["analytical_frozen"] = {"metrics": s_an, "risk": rk_an}

        # 2) Analytical + Linear Residual
        p_lin = lin_model.predict(inp_ev)
        s_lin, d_lin = compute_trajectory_metrics(p_lin["uv_pred"], inp_ev, tgt_ev)
        rk_lin = compute_risk_metrics(p_lin["risk_prob"], ~d_lin["all30"], inp_ev["query_ok"])
        sp_out["analytical_residual_linear"] = {
            "metrics": s_lin,
            "risk": rk_lin,
            "vs_analytical": clustered_paired_ci(d_lin["all30"], d_an["all30"], inp_ev["course_idx"]),
        }

        # 3 & 4) Neural models (3 seeds + 3-seed ensemble)
        seed_res = {"direct": [], "physics_residual": []}
        ev_uvs = {"direct": [], "physics_residual": []}
        ev_rks = {"direct": [], "physics_residual": []}
        ev_vals = {"direct": [], "physics_residual": []}

        for mode in ("direct", "physics_residual"):
            for k_sd, (net, cal_fn) in enumerate(zip(trained_models[mode], cal_fns[mode])):
                o_ev = infer_neural(net, inp_ev, norm, device)
                sm, dm = compute_trajectory_metrics(o_ev["uv_pred"], inp_ev, tgt_ev)
                rkp = cal_fn(o_ev["risk_logits"])
                rkm = compute_risk_metrics(rkp, ~dm["all30"], inp_ev["query_ok"])
                seed_res[mode].append({
                    "seed": seeds[k_sd],
                    "all30_rate": sm["all30_rate"],
                    "start_all30": sm["start_all30"],
                    "moved_all30": sm["moved_all30"],
                    "peak_med_mm": sm["peak_med_mm"],
                    "auroc": rkm["auroc"],
                    "brier": rkm["brier"],
                    "ece": rkm["ece"],
                    "vs_analytical": clustered_paired_ci(dm["all30"], d_an["all30"], inp_ev["course_idx"]),
                    "vs_linear": clustered_paired_ci(dm["all30"], d_lin["all30"], inp_ev["course_idx"]),
                })
                ev_uvs[mode].append(o_ev["uv_pred"])
                ev_rks[mode].append(rkp)
                ev_vals[mode].append(o_ev["value_pred"])

            # 3-seed mean trajectory & risk
            ens_uv = np.mean(ev_uvs[mode], axis=0)
            ens_rk = np.mean(ev_rks[mode], axis=0)
            s_ens, d_ens = compute_trajectory_metrics(ens_uv, inp_ev, tgt_ev)
            r_ens = compute_risk_metrics(ens_rk, ~d_ens["all30"], inp_ev["query_ok"])
            seed_all30s = [x["all30_rate"] for x in seed_res[mode]]
            sp_out[mode] = {
                "per_seed": seed_res[mode],
                "seed_mean_all30": float(np.mean(seed_all30s)),
                "seed_std_all30": float(np.std(seed_all30s)),
                "ensemble_metrics": s_ens,
                "ensemble_risk": r_ens,
                "ensemble_vs_analytical": clustered_paired_ci(d_ens["all30"], d_an["all30"], inp_ev["course_idx"]),
                "ensemble_vs_linear": clustered_paired_ci(d_ens["all30"], d_lin["all30"], inp_ev["course_idx"]),
            }

        # Required ablations on PhysicsResidualNeural (averaged across 3 seeds)
        shuf_uvs, shuf_rks, nocorr_rks = [], [], []
        for k_sd, (net, cal_fn) in enumerate(zip(trained_models["physics_residual"], cal_fns["physics_residual"])):
            o_sh = infer_neural(net, inp_ev, norm, device, shuffle_demo_seed=900 + k_sd)
            shuf_uvs.append(o_sh["uv_pred"])
            shuf_rks.append(cal_fn(o_sh["risk_logits"]))
            o_nc = infer_neural(net, inp_ev, norm, device, zero_correction=True)
            nocorr_rks.append(cal_fn(o_nc["risk_logits"]))
        s_sh, d_sh = compute_trajectory_metrics(np.mean(shuf_uvs, axis=0), inp_ev, tgt_ev)
        r_sh = compute_risk_metrics(np.mean(shuf_rks, axis=0), ~d_sh["all30"], inp_ev["query_ok"])
        r_nc = compute_risk_metrics(np.mean(nocorr_rks, axis=0), ~d_an["all30"], inp_ev["query_ok"])
        sp_out["ablate_shuffled_demo"] = {
            "metrics": s_sh,
            "risk": r_sh,
            "vs_proposed": clustered_paired_ci(d_sh["all30"], compute_trajectory_metrics(np.mean(ev_uvs["physics_residual"], axis=0), inp_ev, tgt_ev)[1]["all30"], inp_ev["course_idx"]),
        }
        sp_out["ablate_no_correction"] = {"metrics": s_an, "risk": r_nc}

        # Secondary question: Second-film acquisition comparison
        scores_ev = {
            "heuristic": heuristic_risk_score(inp_ev),
            "nonneural_risk": p_lin["risk_prob"],
            "nonneural_value": p_lin["exp_gain"],
            "learned_risk": np.mean(ev_rks["physics_residual"], axis=0),
            "learned_value": np.mean(ev_vals["physics_residual"], axis=0),
        }
        sp_out["acquisition"] = evaluate_acquisition(
            inp_cal, tgt_cal, inp_ev, tgt_ev, scores_cal, scores_ev,
            tgt_ev["film1_all30"], tgt_ev["film2_all30"],
        )

        # Print concise summary table
        for name, m_obj, rk_obj in [
            ("analytical_frozen", s_an, rk_an),
            ("analytical_residual_linear", s_lin, rk_lin),
            ("direct (3-seed ens)", sp_out["direct"]["ensemble_metrics"], sp_out["direct"]["ensemble_risk"]),
            ("physics_residual (3-seed ens)", sp_out["physics_residual"]["ensemble_metrics"], sp_out["physics_residual"]["ensemble_risk"]),
            ("ablate_shuffled_demo", s_sh, r_sh),
        ]:
            print(f"  {name:30s} | all30={m_obj['all30_rate']*100:5.1f}% (start={m_obj['start_all30']*100:5.1f}% moved={m_obj['moved_all30']*100:5.1f}%) "
                  f"| pk_med={m_obj['peak_med_mm']:5.1f}mm p90={m_obj['peak_p90_mm']:6.1f}mm "
                  f"| AUROC={rk_obj['auroc']:.3f} Brier={rk_obj['brier']:.3f} ECE={rk_obj['ece']:.3f}")
        ci_pr_an = sp_out["physics_residual"]["ensemble_vs_analytical"]
        ci_pr_lin = sp_out["physics_residual"]["ensemble_vs_linear"]
        print(f"  Paired diff (physics_residual - analytical): {ci_pr_an['diff']*100:+.2f} pp 95%CI [{ci_pr_an['ci95'][0]*100:+.2f}, {ci_pr_an['ci95'][1]*100:+.2f}]")
        print(f"  Paired diff (physics_residual - linear):     {ci_pr_lin['diff']*100:+.2f} pp 95%CI [{ci_pr_lin['ci95'][0]*100:+.2f}, {ci_pr_lin['ci95'][1]*100:+.2f}]")

        acq = sp_out["acquisition"]
        print(f"  Acquisition | 1-film={acq['always_one']['all30']*100:.1f}% | 2-film={acq['always_two_halfway']['all30']*100:.1f}%")
        for btag, bdict in acq["by_budget"].items():
            line = " | ".join(f"{k}:{v['all30']*100:.1f}%({v['films_per_course']:.2f}f)" for k, v in bdict.items())
            print(f"    [{btag}] {line}")

        res["splits"][sp_name] = sp_out
        if sp_name == "dev_id":
            vis_bundle = {
                "uv_analytical": inp_ev["nom_uv"],
                "uv_linear": p_lin["uv_pred"],
                "uv_direct": np.mean(ev_uvs["direct"], axis=0),
                "uv_proposed": np.mean(ev_uvs["physics_residual"], axis=0),
                "risk_analytical": heur_cal_fn(heuristic_risk_score(inp_ev)),
                "risk_proposed": np.mean(ev_rks["physics_residual"], axis=0),
                "value_proposed": np.mean(ev_vals["physics_residual"], axis=0),
            }

    # Save machine-readable results & visualization arrays
    out_json = os.path.join(args.out, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    np.savez_compressed(os.path.join(args.out, "dev_id_preds.npz"), **vis_bundle)
    print(f"\nSaved full comparison results to {out_json}")


if __name__ == "__main__":
    main()
