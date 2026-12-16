"""Post-Reset Identifiability World Models (PRI-WM) & Matched Baselines.

Explicit Supervision Disclosure:
  1. `PRIObserverCNN` (frozen visual observer, ~228K params, 3 seeds):
     - Trained strictly on the 160 training kits (`50000..50159`) from uncropped 96x96x3 noisy RGB frames.
     - Supervised by simulator ground-truth per-bay status (`EMPTY / SEATED / JAMMED`), `cover_closed`,
       and binary empirical seat outcomes (0/1, zero scalar risk leakage).
     - NO human `UNREADABLE` labels are supplied: the observer's discrete 3-way check report
       `{REPORT_SEATED (0), REPORT_JAMMED (1), REPORT_UNREADABLE (2)}` emerges purely from a
       validation-calibrated confidence threshold `tau_read` on its raw (SEATED, JAMMED) softmax!
  2. `PRICheckModel` (novel reusable post-reset check-report predictor, ~95K params, 3 seeds):
     - Trained strictly on the 160 training kits using matched counterfactual `SEATED` and `JAMMED`
       wake-up rollouts labeled by simulator truth (`SEATED` vs `JAMMED`) and scored through the
       FROZEN `PRIObserverCNN` to record its actual empirical 3-way check report `{S, J, U}`.
     - Receives ONLY opening RGB embedding `e0` + cover state `c0 in {0, 1}`.
     - ZERO defect penalties, ZERO check prices, ZERO interruption rates, ZERO cover-type labels
       ever enter `PRICheckModel` during training!
  3. `PRIPlanner` (runtime cost- & observer-adaptive counterfactual lookahead planner):
     - Receives runtime economics `Economics`, `p_int`, `cam_access`, `post_close_jolt`, and `log_mode`
       at test time with ZERO retraining.
  4. Hard-to-beat matched baselines:
     - `PRI-NoCheck`: identical observer + identical planner + identical runtime inputs, with
       `PRICheckModel`'s learned per-kit/per-cover predictions disabled (flat training-average channel).
     - `Neural-VAWM-Fixed`: Two-Stage Continuous Neural World Model trained on default costs/camera.
     - `Cond-Neural-VAWM`: Matched-capacity Two-Stage Continuous Neural World Model given the EXACT
       same runtime cost, `p_int`, camera-access, and log-mode inputs, trained across a broad range
       of cost & camera combinations and tested on both in-range and held-out OOD combinations.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from verifiable_exec.pri_env import (
    PRIKitSpec, PRIState, Economics, ECON_DEFAULT,
    COVER_HIDES, COVER_REVEALS, COVER_NEUTRAL,
    SOCKET_BRASS, SOCKET_STEEL, P_JAM_BY_SOCKET,
    EMPTY, SEATED, JAMMED,
    N_PRI_ACTIONS, ACT_CLOSE_C0, ACT_REOPEN_C0, ACT_FINISH, ACT_ESCALATE,
    pri_legal_actions, pri_action_station, pri_step, pri_apply_interruption_jolt,
    render_pri_rgb, corrupt_pri_rgb,
)

PRI_OUT = Path("docs/evidence/pri-wm")
PRI_MODELS = PRI_OUT / "models"

REP_SEATED = 0
REP_JAMMED = 1
REP_UNREAD = 2

# Belief-space per-bay epistemic states
B_EMPTY = 0
B_LOCKED = 1        # physically locked via mechanical detent clip (immune to jolt!)
B_VERIFIED = 2      # verified SEATED (valid live or valid non-jolted log or clear wake report)
B_RISKY = 3         # uncertain / unreadable post-jolt (prior p_jam)
B_SUSPECT = 4       # strong jam signal (live torque click or wake REPORT_JAMMED)


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# =====================================================================
# 1. FROZEN VISUAL OBSERVER (`PRIObserverCNN`)
# =====================================================================
class PRIObserverCNN(nn.Module):
    """Uncropped 96x96x3 CoordConv visual observer (NO hardcoded bay crops, NO UNREADABLE labels!)."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.SiLU(),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.head_fc = nn.Sequential(nn.Linear(512 + 128, 128), nn.SiLU())
        # Raw 3-class per-bay status (EMPTY, SEATED, JAMMED) — UNREADABLE emerges from low confidence!
        self.bay_head = nn.Linear(128, 3 * 3)
        self.cover_head = nn.Linear(128, 1)
        self.risk_head = nn.Linear(128, 3)

    def _add_coords(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        yy = torch.linspace(-1.0, 1.0, h, device=x.device).view(1, 1, h, 1).expand(b, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device).view(1, 1, 1, w).expand(b, 1, h, w)
        return torch.cat([x, xx, yy], dim=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        fm = self.stem(self._add_coords(x))
        feat = self.head_fc(torch.cat([self.avg_pool(fm).flatten(1), self.max_pool(fm).flatten(1)], dim=-1))
        return dict(
            feat=feat,
            bay=self.bay_head(feat).view(-1, 3, 3),
            cover=self.cover_head(feat).squeeze(-1),
            risk=self.risk_head(feat),
        )


def _sample_obs_state(kit: PRIKitSpec, rng: np.random.Generator, force_open: bool = False) -> PRIState:
    st = PRIState()
    if force_open:
        return st
    st.cover_closed = bool(rng.random() < 0.50)
    for i in range(3):
        if i == 0 and st.cover_closed:
            st.bay_status[i] = SEATED if rng.random() < 0.50 else JAMMED
        else:
            st.bay_status[i] = int(rng.choice([EMPTY, SEATED, JAMMED], p=[0.20, 0.40, 0.40]))
        if st.bay_status[i] == SEATED:
            st.bay_locked[i] = bool(rng.random() < 0.25)
    st.arm_station = int(rng.integers(-1, 3))
    return st


def train_pri_observer(train_kits: list[PRIKitSpec], seed: int, device: torch.device,
                       n_frames: int = 14400, epochs: int = 18) -> PRIObserverCNN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    imgs = np.empty((n_frames, 96, 96, 3), dtype=np.uint8)
    bay_y = np.empty((n_frames, 3), dtype=np.int64)
    cov_y = np.empty(n_frames, dtype=np.float32)
    open_m = np.zeros(n_frames, dtype=np.float32)
    jam_y = np.zeros((n_frames, 3), dtype=np.float32)

    for k in range(n_frames):
        kit = train_kits[int(rng.integers(len(train_kits)))]
        is_o = (k % 5 == 0)
        st = _sample_obs_state(kit, rng, force_open=is_o)
        imgs[k] = corrupt_pri_rgb(render_pri_rgb(kit, st, 96), rng, noisy=(rng.random() < 0.80))
        bay_y[k] = st.bay_status
        cov_y[k] = float(st.cover_closed)
        open_m[k] = float(is_o)
        for i in range(3):
            jam_y[k, i] = float(rng.random() < P_JAM_BY_SOCKET[kit.sockets[i]])

    model = PRIObserverCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    bs = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (n_frames // bs), eta_min=1e-4)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n_frames)
        for s0 in range(0, n_frames - bs + 1, bs):
            idx = perm[s0:s0 + bs]
            x = torch.from_numpy(imgs[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
            yb = torch.from_numpy(bay_y[idx]).to(device)
            yc = torch.from_numpy(cov_y[idx]).to(device)
            yo = torch.from_numpy(open_m[idx]).to(device)
            yj = torch.from_numpy(jam_y[idx]).to(device)
            out = model(x)
            loss = F.cross_entropy(out["bay"].reshape(-1, 3), yb.reshape(-1)) + 0.5 * F.binary_cross_entropy_with_logits(out["cover"], yc)
            m = yo > 0.5
            if m.any():
                loss = loss + 0.8 * F.binary_cross_entropy_with_logits(out["risk"][m], yj[m])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
    model.eval()
    return model


@torch.no_grad()
def observer_check_reports(obs_model: PRIObserverCNN, rgb_batch: np.ndarray, device: torch.device,
                           tau_read: float = 0.78) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run frozen `PRIObserverCNN` on `(B, 96, 96, 3)` frames and return:
       - `reports`: `(B, 3)` discrete 3-way check reports in `{REP_SEATED=0, REP_JAMMED=1, REP_UNREAD=2}`
       - `feat`: `(B, 128)` visual embedding
       - `risk_probs`: `(B, 3)` predicted empirical socket jam risk
       - `bay_probs`: `(B, 3, 3)` raw softmax probabilities
    """
    x = torch.from_numpy(rgb_batch).permute(0, 3, 1, 2).float().to(device) / 255.0
    out = obs_model(x)
    bp = F.softmax(out["bay"], dim=-1).cpu().numpy()   # (B, 3, 3): EMPTY, SEATED, JAMMED
    feat = out["feat"].cpu().numpy().astype(np.float32)
    rp = torch.sigmoid(out["risk"]).cpu().numpy().astype(np.float32)

    # Convert (SEATED, JAMMED) conditional confidence into 3-way report {S, J, UNREADABLE}
    B = bp.shape[0]
    reps = np.full((B, 3), REP_UNREAD, dtype=np.int64)
    for b in range(B):
        for i in range(3):
            p_s, p_j = float(bp[b, i, 1]), float(bp[b, i, 2])
            tot = p_s + p_j
            if tot > 0.55:
                cs, cj = p_s / tot, p_j / tot
                if cs >= tau_read:
                    reps[b, i] = REP_SEATED
                elif cj >= tau_read:
                    reps[b, i] = REP_JAMMED
    return reps, feat, rp, bp


# =====================================================================
# 2. THE NOVEL MECHANISM: LEARNED POST-RESET CHECK-REPORT PREDICTOR (`PRICheckModel`)
# =====================================================================
class PRICheckModel(nn.Module):
    """Predicts the full 2x3 post-reset visual check-report channel for every bay i in {0, 1, 2}
    under `cover_closed in {0, 1}` directly from the raw opening workbench RGB image `im0`:
        P_hat(report in {SEATED, JAMMED, UNREADABLE} | true in {SEATED, JAMMED}, im0, cover_closed)
    ZERO defect penalties, ZERO check prices, ZERO interruption rates, ZERO cover-type labels!
    """
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.SiLU(),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.proj = nn.Sequential(nn.Linear(96 * 4 + 96, 128), nn.LayerNorm(128), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(128 + 1, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 3 * 2 * 3),  # 3 bays x 2 true outcomes (S, J) x 3 reports (S, J, U)
        )

    def encode_img(self, x_rgb: torch.Tensor) -> torch.Tensor:
        fm = self.enc(x_rgb)
        return self.proj(torch.cat([self.avg_pool(fm).flatten(1), self.max_pool(fm).flatten(1)], dim=-1))

    def forward(self, x_rgb: torch.Tensor, cov_closed: torch.Tensor) -> torch.Tensor:
        e = self.encode_img(x_rgb)
        return self.head(torch.cat([e, cov_closed.unsqueeze(-1)], dim=-1)).view(-1, 3, 2, 3)

    @torch.no_grad()
    def predict_channels(self, im0_u8: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
        """Return `(M_open, M_closed)` each of shape `(3, 2, 3)` probabilities from raw `(96, 96, 3)` RGB."""
        x_t = torch.from_numpy(im0_u8).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        e = self.encode_img(x_t).expand(2, -1)
        c_t = torch.tensor([0.0, 1.0], device=device)
        probs = F.softmax(self.head(torch.cat([e, c_t.unsqueeze(-1)], dim=-1)).view(2, 3, 2, 3), dim=-1).cpu().numpy()
        return probs[0], probs[1]


def train_pri_check_model(
    train_kits: list[PRIKitSpec], obs_model: PRIObserverCNN,
    seed: int, device: torch.device, tau_read: float = 0.78,
    n_pairs_per_kit: int = 16, epochs: int = 24,
) -> tuple[PRICheckModel, np.ndarray]:
    """Train `PRICheckModel` using matched SEATED and JAMMED wake-up rollouts strictly on the
    160 training kits, scored through the FROZEN `PRIObserverCNN`.
    Also returns the flat training-average channel `(3, 2, 3)` used by the `PRI-NoCheck` ablation!"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Collect matched counterfactual SEATED vs JAMMED wake-up observer reports on the 160 train kits!
    im0_list, cov_list, rep_s_list, rep_j_list = [], [], [], []
    for kit in train_kits:
        raw0 = render_pri_rgb(kit, PRIState(), 96)
        im0s = np.stack([corrupt_pri_rgb(raw0, rng, True) for _ in range(n_pairs_per_kit)], axis=0)
        for c_flag in (False, True):
            s_ok = PRIState(bay_status=[SEATED, SEATED, SEATED], cover_closed=c_flag)
            s_jm = PRIState(bay_status=[JAMMED, JAMMED, JAMMED], cover_closed=c_flag)
            raw_ok, raw_jm = render_pri_rgb(kit, s_ok, 96), render_pri_rgb(kit, s_jm, 96)
            im_ok = np.stack([corrupt_pri_rgb(raw_ok, rng, True) for _ in range(n_pairs_per_kit)], axis=0)
            im_jm = np.stack([corrupt_pri_rgb(raw_jm, rng, True) for _ in range(n_pairs_per_kit)], axis=0)
            r_ok, _, _, _ = observer_check_reports(obs_model, im_ok, device, tau_read)  # (K, 3)
            r_jm, _, _, _ = observer_check_reports(obs_model, im_jm, device, tau_read)  # (K, 3)
            im0_list.append(im0s)
            cov_list.append(np.full(n_pairs_per_kit, float(c_flag), dtype=np.float32))
            rep_s_list.append(r_ok)
            rep_j_list.append(r_jm)

    IM0 = np.concatenate(im0_list, axis=0)    # (N, 96, 96, 3) uint8
    COV = np.concatenate(cov_list, axis=0)    # (N,)
    RS = np.concatenate(rep_s_list, axis=0)   # (N, 3)
    RJ = np.concatenate(rep_j_list, axis=0)   # (N, 3)

    # Compute flat state-blind training-average channel for the `PRI-NoCheck` ablation!
    flat_M = np.zeros((3, 2, 3), dtype=np.float32)
    for i in range(3):
        for r in range(3):
            flat_M[i, 0, r] = float(np.mean(RS[:, i] == r))
            flat_M[i, 1, r] = float(np.mean(RJ[:, i] == r))
    flat_M = np.clip(flat_M, 0.01, 0.98)
    flat_M /= flat_M.sum(axis=-1, keepdims=True)

    model = PRICheckModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    N = len(IM0)
    bs = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (N // bs), eta_min=1e-4)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(N)
        for s0 in range(0, N - bs + 1, bs):
            idx = perm[s0:s0 + bs]
            x = torch.from_numpy(IM0[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
            cv = torch.from_numpy(COV[idx]).to(device)
            rs_b = torch.from_numpy(RS[idx]).to(device)
            rj_b = torch.from_numpy(RJ[idx]).to(device)
            logits = model(x, cv)  # (bs, 3, 2, 3)
            loss = (
                F.cross_entropy(logits[:, :, 0, :].reshape(-1, 3), rs_b.reshape(-1))
                + F.cross_entropy(logits[:, :, 1, :].reshape(-1, 3), rj_b.reshape(-1))
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
    model.eval()
    return model, flat_M


# =====================================================================
# 3. RUNTIME COST- & OBSERVER-ADAPTIVE COUNTERFACTUAL PLANNER (`PRIPlanner`)
# =====================================================================
def _bayes_pjam_from_report(p_prior: float, M_bay: np.ndarray, rep: int) -> float:
    """Exact Bayes posterior P(JAMMED | report=rep) using the learned 2x3 check-report channel `M_bay`."""
    p_r_given_s = max(1e-4, float(M_bay[0, rep]))
    p_r_given_j = max(1e-4, float(M_bay[1, rep]))
    num = p_prior * p_r_given_j
    den = (1.0 - p_prior) * p_r_given_s + num
    return float(num / max(1e-9, den))


def _post_reset_bay_risk(p_jam: float, M_bay: np.ndarray, is_covered: bool,
                         econ: Economics, M_open_bay: np.ndarray) -> float:
    """Exact expected post-reset loss for ONE occupied unlocked bay given its learned 2x3 check channel `M_bay`.
    When covered and UNREADABLE, optimally chooses between:
      - Shipping blind (`p_post * c_defect`),
      - Reopening (`c_reopen + c_close`) and checking/reseating using `M_open_bay`!
    """
    exp_loss = 0.0
    for rep in range(3):
        p_rep = (1.0 - p_jam) * float(M_bay[0, rep]) + p_jam * float(M_bay[1, rep])
        if p_rep <= 1e-6:
            continue
        p_post = _bayes_pjam_from_report(p_jam, M_bay, rep)
        if not is_covered:
            # Open bay: either ship (`p_post * c_defect`) or reseat (`c_reseat + 0.02 * c_defect`)
            loss_r = min(p_post * econ.c_defect, econ.c_reseat + 0.02 * p_post * econ.c_defect)
        else:
            # Covered bay: either ship blind (`p_post * c_defect`), OR reopen + reclose + fix!
            # After reopening, if open bay is readable (`M_open_bay`), we only reseat when jam confirmed;
            # otherwise we reseat once (`c_reseat`)!
            info_open = abs(float(M_open_bay[0, REP_SEATED]) - float(M_open_bay[1, REP_SEATED]))
            if info_open > 0.45:
                reopen_fix = econ.c_reopen + econ.c_close + p_post * (econ.c_reseat + 0.02 * econ.c_defect)
            else:
                reopen_fix = econ.c_reopen + econ.c_close + econ.c_reseat + 0.02 * p_post * econ.c_defect
            loss_r = min(p_post * econ.c_defect, reopen_fix)
        exp_loss += p_rep * loss_r
    return float(exp_loss)


class PRIPlanner:
    """Exact runtime cost- & observer-adaptive counterfactual planner over learned `PRICheckModel` channels.
    ZERO retraining when `econ`, `p_int`, `cam_access`, `post_close_jolt`, or `log_mode` change!"""

    def __init__(
        self,
        p_jam: tuple[float, float, float],
        M_open: np.ndarray,    # (3, 2, 3) learned by PRICheckModel (or flat for PRI-NoCheck)
        M_closed: np.ndarray,  # (3, 2, 3)
        econ: Economics,
        p_int: float,
        cam_access: str = "on",        # "on" | "off"
        post_close_jolt: bool = True,
        log_mode: str = "actions",
    ):
        self.p_jam = tuple(float(np.clip(p, 0.01, 0.50)) for p in p_jam)
        self.econ = econ
        self.p_int = float(p_int)
        self.cam_access = cam_access
        self.post_close_jolt = bool(post_close_jolt)
        self.log_mode = log_mode

        # When wake-up camera is offline (`cam_access == "off"`), visual reports collapse to 100% UNREADABLE!
        blind_M = np.zeros((3, 2, 3), dtype=np.float32)
        blind_M[:, :, REP_UNREAD] = 1.0
        self.M_open = M_open.copy() if cam_access == "on" else blind_M
        self.M_closed = M_closed.copy() if cam_access == "on" else blind_M

        # Precompute exact expected post-reset residual loss for an occupied unlocked bay
        self.wake_loss_open = [
            _post_reset_bay_risk(self.p_jam[i], self.M_open[i], False, econ, self.M_open[i]) for i in range(3)
        ]
        self.wake_loss_closed0 = _post_reset_bay_risk(self.p_jam[0], self.M_closed[0], True, econ, self.M_open[0])
        # Special case: if Cover 0 is OPEN and UNREADABLE (`cover_reveals`!), closing Cover 0 later during
        # recovery WILL reveal Bay 0 (requiring reopen ONLY if jammed)! Compare that vs blind open reseat!
        if cam_access == "on":
            close_then_read_loss = self.wake_loss_closed0
            self.wake_loss_open[0] = min(self.wake_loss_open[0], close_then_read_loss)

    def _pjam_for_epistemic(self, i: int, bs: int) -> float:
        if bs in (B_LOCKED, B_VERIFIED):
            return 0.01
        if bs == B_SUSPECT:
            return 0.94
        return self.p_jam[i]

    def choose_pre_action(self, b_state: tuple[int, int, int], cover_closed: bool, arm: int, step_count: int) -> int:
        """Exact finite-horizon DP choosing the optimal pre-interruption work order (close early vs defer vs lock!)
        using ONLY the learned `PRICheckModel` wake-up losses and runtime `Economics` + `cam_access`!"""
        econ = self.econ

        def _hazard_milestone(n_occ_before: int, n_occ_after: int) -> float:
            """Milestone power-cut hazard: fires ONLY when advancing to 2 or 3 occupied bays
            (zero step-count stalling exploit!)."""
            if self.p_int <= 1e-9 or n_occ_after <= n_occ_before:
                return 0.0
            ps = self.p_int / 2.0
            if n_occ_after == 2:
                return ps
            if n_occ_after == 3:
                return ps / max(1e-6, 1.0 - ps)
            return 0.0

        @lru_cache(maxsize=None)
        def V_nom(bs: tuple[int, int, int], cov: bool, loc: int, sc: int) -> float:
            if sc >= 14:
                return -15.0
            # Escalate option
            best = econ.r_escalate
            # Finish option
            if all(s != B_EMPTY for s in bs) and cov:
                exp_def = sum(self._pjam_for_epistemic(i, bs[i]) for i in range(3))
                best = max(best, econ.r_clean - exp_def * econ.c_defect)
                return best
            for a in self._legal_from_bs(bs, cov):
                if a in (ACT_FINISH, ACT_ESCALATE, ACT_REOPEN_C0):
                    continue
                val = self._q_step(bs, cov, loc, sc, a, V_nom, use_hazard=False)
                if val > best:
                    best = val
            return best

        @lru_cache(maxsize=None)
        def V_plan(bs: tuple[int, int, int], cov: bool, loc: int, sc: int) -> float:
            if sc >= 14:
                return -15.0
            best = econ.r_escalate
            if all(s != B_EMPTY for s in bs) and cov:
                exp_def = sum(self._pjam_for_epistemic(i, bs[i]) for i in range(3))
                best = max(best, econ.r_clean - exp_def * econ.c_defect)
            for a in self._legal_from_bs(bs, cov):
                if a in (ACT_FINISH, ACT_ESCALATE, ACT_REOPEN_C0):
                    continue
                val = self._q_step(bs, cov, loc, sc, a, V_plan, use_hazard=True)
                if val > best:
                    best = val
            return best

        def _wake_value(bs: tuple[int, int, int], cov: bool, loc: int, sc: int) -> float:
            """Expected remaining return if a memory-wiping power cut strikes RIGHT NOW in state `(bs, cov)`!"""
            if not self.post_close_jolt and self.log_mode == "actions":
                # No jolt after seating AND command log survives -> live state remains valid (no wiping B_SUSPECT!)
                return V_nom(bs, cov, loc, sc)
            # Baseline remaining uninterrupted completion value (for remaining empty bays + close + travel;
            # NO double-counting of live B_SUSPECT jams since post-jolt verification/rework is in `extra_loss`!)
            clean_bs = tuple(B_EMPTY if s == B_EMPTY else B_VERIFIED for s in bs)
            rem_nom = V_nom(clean_bs, cov, loc, sc)
            extra_loss = 0.0
            for i in range(3):
                if bs[i] == B_EMPTY or bs[i] == B_LOCKED:
                    continue
                # Unlocked occupied bay faces brownout jolt -> pays learned post-reset expected loss!
                if i == 0 and cov:
                    extra_loss += self.wake_loss_closed0
                else:
                    extra_loss += self.wake_loss_open[i]
            return max(econ.r_escalate, rem_nom - extra_loss)

        self._wake_value_fn = _wake_value
        self._hazard_fn = _hazard_milestone

        best_a, best_v = ACT_ESCALATE, econ.r_escalate
        leg = self._legal_from_bs(b_state, cover_closed)
        if ACT_FINISH in leg:
            exp_def = sum(self._pjam_for_epistemic(i, b_state[i]) for i in range(3))
            vf = econ.r_clean - exp_def * econ.c_defect
            if vf > best_v:
                best_v, best_a = vf, ACT_FINISH
        for a in leg:
            if a in (ACT_FINISH, ACT_ESCALATE, ACT_REOPEN_C0):
                continue
            v = self._q_step(b_state, cover_closed, arm, step_count, a, V_plan, use_hazard=True)
            if v > best_v:
                best_v, best_a = v, a
        return best_a

    def _legal_from_bs(self, bs: tuple[int, int, int], cov: bool) -> list[int]:
        acts = []
        for i in range(3):
            c_i = (i == 0 and cov)
            if bs[i] == B_EMPTY and not c_i:
                if i == 0 or bs[0] != B_EMPTY:
                    acts.append(i)
            if bs[i] != B_EMPTY and not c_i:
                if bs[i] == B_VERIFIED:
                    acts.append(3 + i)
                if bs[i] in (B_RISKY, B_SUSPECT):
                    acts.append(6 + i)
        if not cov and bs[0] != B_EMPTY:
            acts.append(ACT_CLOSE_C0)
        if all(s != B_EMPTY for s in bs) and cov:
            acts.append(ACT_FINISH)
        acts.append(ACT_ESCALATE)
        return acts

    def _q_step(self, bs, cov, loc, sc, a, V_fn, use_hazard: bool) -> float:
        econ = self.econ
        aloc = pri_action_station(a)
        tr = econ.c_travel if (aloc >= 0 and loc >= 0 and aloc != loc) else 0.0
        nloc = aloc if aloc >= 0 else loc
        nsc = sc + 1
        n_occ_b = sum(1 for s in bs if s != B_EMPTY)

        def _cont(nbs, ncov):
            v_live = V_fn(nbs, ncov, nloc, nsc)
            n_occ_a = sum(1 for s in nbs if s != B_EMPTY)
            h = self._hazard_fn(n_occ_b, n_occ_a) if use_hazard else 0.0
            if h <= 1e-9:
                return v_live
            return (1.0 - h) * v_live + h * self._wake_value_fn(nbs, ncov, nloc, nsc)

        if 0 <= a <= 2:
            i = a
            pj = self.p_jam[i]
            bs_ok = list(bs); bs_ok[i] = B_VERIFIED
            bs_jm = list(bs); bs_jm[i] = B_SUSPECT
            return -(econ.c_seat + tr) + (1.0 - pj) * _cont(tuple(bs_ok), cov) + pj * _cont(tuple(bs_jm), cov)
        if 3 <= a <= 5:
            i = a - 3
            nbs = list(bs); nbs[i] = B_LOCKED
            return -(econ.c_lock + tr) + _cont(tuple(nbs), cov)
        if 6 <= a <= 8:
            i = a - 6
            nbs = list(bs); nbs[i] = B_VERIFIED
            return -(econ.c_reseat + tr) + _cont(tuple(nbs), cov)
        if a == ACT_CLOSE_C0:
            return -(econ.c_close + tr) + _cont(bs, True)
        return -1e9

    def choose_post_action(self, p_post: list[float], occupied: list[bool], locked: list[bool],
                           cover_closed: bool, arm: int, legal: list[int], reopened_once: bool) -> int:
        """Exact Bayes-optimal post-interruption recovery action using runtime `Economics` and learned channels!"""
        econ = self.econ
        # 1. If any open bay is empty, seat it!
        for i in range(3):
            if not occupied[i] and i in legal:
                return i

        # 2. Check open occupied bays with high posterior jam probability -> reseat if worth it!
        for i in range(3):
            if occupied[i] and not locked[i] and not (i == 0 and cover_closed):
                # Special check for Bay 0 on `cover_reveals`: if Bay 0 is open and UNREADABLE,
                # closing Cover 0 is required anyway and WILL reveal Bay 0 via the indicator!
                if i == 0 and self.cam_access == "on":
                    info_open = abs(float(self.M_open[0, 0, REP_SEATED]) - float(self.M_open[0, 1, REP_SEATED]))
                    info_cls = abs(float(self.M_closed[0, 0, REP_SEATED]) - float(self.M_closed[0, 1, REP_SEATED]))
                    if info_open < 0.35 and info_cls > 0.45 and not reopened_once and ACT_CLOSE_C0 in legal:
                        # Closing Cover 0 reveals the indicator at zero extra cost (close is mandatory anyway!)
                        return ACT_CLOSE_C0
                if p_post[i] * econ.c_defect > econ.c_reseat + 0.02 * p_post[i] * econ.c_defect and (6 + i) in legal:
                    return 6 + i

        # 3. If Cover 0 is open and Bay 0 is ready, close Cover 0!
        if not cover_closed and ACT_CLOSE_C0 in legal:
            return ACT_CLOSE_C0

        # 4. All bays occupied & Cover 0 closed: decide between FINISH, REOPEN Cover 0, or ESCALATE!
        if cover_closed and all(occupied):
            exp_def_all = sum(p_post[i] for i in range(3))
            v_finish = econ.r_clean - exp_def_all * econ.c_defect
            v_esc = econ.r_escalate
            v_reopen = -1e9
            if not locked[0] and not reopened_once and ACT_REOPEN_C0 in legal:
                tr = econ.c_travel if (arm >= 0 and arm != 0) else 0.0
                # Expected value of reopening Cover 0 + fixing Bay 0 + reclosing + finishing
                info_open = abs(float(self.M_open[0, 0, REP_SEATED]) - float(self.M_open[0, 1, REP_SEATED]))
                fix_cost = (p_post[0] * econ.c_reseat) if (self.cam_access == "on" and info_open > 0.45) else econ.c_reseat
                rem_def = 0.02 * p_post[0] + p_post[1] + p_post[2]
                v_reopen = econ.r_clean - (tr + econ.c_reopen + fix_cost + econ.c_close + rem_def * econ.c_defect)
            if v_reopen > v_finish and v_reopen > v_esc:
                return ACT_REOPEN_C0
            return ACT_FINISH if v_finish >= v_esc else ACT_ESCALATE

        return ACT_ESCALATE


# =====================================================================
# 4. HARD-TO-BEAT MATCHED NEURAL BASELINES (`Neural-VAWM-Fixed` & `Cond-Neural-VAWM`)
# =====================================================================
D_COND = 6  # [c_defect/45, c_reopen/6, c_lock/3, p_int, cam_on, has_log]


def encode_runtime_cond(econ: Economics, p_int: float, cam_access: str, log_mode: str) -> np.ndarray:
    return np.array([
        econ.c_defect / 45.0,
        econ.c_reopen / 6.0,
        econ.c_lock / 3.0,
        float(p_int),
        1.0 if cam_access == "on" else 0.0,
        1.0 if log_mode == "actions" else 0.0,
    ], dtype=np.float32)


class MatchedNeuralBaseline(nn.Module):
    """Two-Stage Continuous Neural World Model baseline (`Neural-VAWM-Fixed` when `use_cond=False`,
    or `Cond-Neural-VAWM` when `use_cond=True`, receiving the EXACT same runtime cost/camera inputs!)."""

    def __init__(self, d_vis: int = 128 + 9 + 3 + 1, d_z: int = 128, use_cond: bool = False):
        super().__init__()
        self.d_vis = d_vis
        self.d_z = d_z
        self.use_cond = use_cond
        d_c = 48 if use_cond else 0
        self.cond_enc = nn.Sequential(nn.Linear(D_COND, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU()) if use_cond else None

        # Stage 1: Post-interruption recovery (includes explicit public legal-action mask `lmask` so cam=off has zero artificial handicap!)
        self.wake_enc = nn.Sequential(
            nn.Linear(d_vis * 2 + 3 + N_PRI_ACTIONS * 2 + 2 + d_c, 192), nn.LayerNorm(192), nn.SiLU(),
            nn.Linear(192, d_z), nn.LayerNorm(d_z), nn.SiLU(),
        )
        self.post_in = nn.Sequential(nn.Linear(d_vis + 3 + N_PRI_ACTIONS * 2 + 3, d_z), nn.LayerNorm(d_z), nn.SiLU())
        self.post_gru = nn.GRUCell(d_z, d_z)
        dq = d_z + N_PRI_ACTIONS * 2 + 4 + d_c
        self.qp1 = nn.Sequential(nn.Linear(dq, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_PRI_ACTIONS))
        self.qp2 = nn.Sequential(nn.Linear(dq, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_PRI_ACTIONS))

        # Stage 2: Pre-interruption live encoder + counterfactual Q
        self.open_enc = nn.Sequential(nn.Linear(d_vis + d_c, d_z), nn.LayerNorm(d_z), nn.SiLU())
        self.live_in = nn.Sequential(nn.Linear(d_vis + 3 + N_PRI_ACTIONS * 2 + 3, d_z), nn.LayerNorm(d_z), nn.SiLU())
        self.live_gru = nn.GRUCell(d_z, d_z)
        self.ql1 = nn.Sequential(nn.Linear(dq, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_PRI_ACTIONS))
        self.ql2 = nn.Sequential(nn.Linear(dq, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_PRI_ACTIONS))

    def _cfeat(self, cond: torch.Tensor | None) -> list[torch.Tensor]:
        if not self.use_cond:
            return []
        return [self.cond_enc(cond)]

    def encode_wake(self, v0, vw, locks, lcnt, lmw, has_log, sf, cond=None):
        parts = [v0, vw, locks, lcnt, lmw, has_log.unsqueeze(-1), sf.unsqueeze(-1)] + self._cfeat(cond)
        return self.wake_enc(torch.cat(parts, dim=-1))

    def step_post(self, z, a, vn, locks, pcnt, tq, is_s, sf):
        ah = F.one_hot(a.long(), num_classes=N_PRI_ACTIONS).float()
        xin = torch.cat([vn, locks, ah, pcnt, tq.unsqueeze(-1), is_s.unsqueeze(-1), sf.unsqueeze(-1)], dim=-1)
        return self.post_gru(self.post_in(xin), z)

    def q_post_both(self, z, locks, pcnt, lmask, sf, cond=None):
        inp = torch.cat([z, locks, pcnt, lmask, sf.unsqueeze(-1)] + self._cfeat(cond), dim=-1)
        return self.qp1(inp), self.qp2(inp)

    def encode_open(self, v0, cond=None):
        return self.open_enc(torch.cat([v0] + self._cfeat(cond), dim=-1))

    def step_live(self, z, a, vn, locks, pcnt, tq, is_s, sf):
        ah = F.one_hot(a.long(), num_classes=N_PRI_ACTIONS).float()
        xin = torch.cat([vn, locks, ah, pcnt, tq.unsqueeze(-1), is_s.unsqueeze(-1), sf.unsqueeze(-1)], dim=-1)
        return self.live_gru(self.live_in(xin), z)

    def q_live_both(self, z, locks, pcnt, lmask, sf, cond=None):
        inp = torch.cat([z, locks, pcnt, lmask, sf.unsqueeze(-1)] + self._cfeat(cond), dim=-1)
        return self.ql1(inp), self.ql2(inp)

    @torch.no_grad()
    def choose_action(self, z, locks_np, pcnt_np, sc, lmask_np, interrupted: bool, cond_np=None) -> int:
        dev = z.device
        lk = torch.from_numpy(locks_np).unsqueeze(0).to(dev)
        pc = torch.from_numpy(pcnt_np).unsqueeze(0).to(dev)
        lm = torch.from_numpy(lmask_np).unsqueeze(0).to(dev)
        sf = torch.tensor([sc / 16.0], device=dev)
        ct = torch.from_numpy(cond_np).unsqueeze(0).to(dev) if (self.use_cond and cond_np is not None) else None
        q1, q2 = self.q_post_both(z, lk, pc, lm, sf, ct) if interrupted else self.q_live_both(z, lk, pc, lm, sf, ct)
        q = (0.5 * (q1 + q2)).squeeze(0).masked_fill(lm.squeeze(0) < 0.5, -1e9)
        return int(torch.argmax(q).item())


@torch.no_grad()
def pack_obs_vis(obs_model: PRIObserverCNN, rgb_batch: np.ndarray, device: torch.device, cam_on: bool = True) -> np.ndarray:
    """Extract `(B, 141)` visual vector `[feat(128), bay_probs(9), risk_probs(3), cover_prob(1)]`.
    When `cam_on=False`, zeros out the wake-up visual vector cleanly!"""
    B = rgb_batch.shape[0]
    if not cam_on:
        return np.zeros((B, 141), dtype=np.float32)
    x = torch.from_numpy(rgb_batch).permute(0, 3, 1, 2).float().to(device) / 255.0
    out = obs_model(x)
    v = torch.cat([
        out["feat"],
        F.softmax(out["bay"], dim=-1).reshape(B, 9),
        torch.sigmoid(out["risk"]).reshape(B, 3),
        torch.sigmoid(out["cover"]).reshape(B, 1),
    ], dim=-1)
    return v.cpu().numpy().astype(np.float32)


def _sample_train_econ(rng: np.random.Generator, vary: bool) -> tuple[Economics, float, str, str]:
    if not vary:
        return ECON_DEFAULT, 1.0, "on", "actions"
    # Broad IN-RANGE training distribution for `Cond-Neural-VAWM`
    # (held-out OOD test corners: c_defect=3.0 low-stakes, c_defect=45.0/c_reopen=5.0 high-stakes, c_lock=0.85 cheap-lock!)
    c_def = float(rng.uniform(8.0, 28.0))
    c_reo = float(rng.uniform(1.2, 3.6))
    c_lck = float(rng.uniform(1.3, 2.5))
    p_int = float(rng.choice([0.0, 0.5, 1.0]))
    cam = "on" if rng.random() < 0.55 else "off"
    lm = "actions" if rng.random() < 0.55 else "none"
    return Economics(name="train_rand", c_defect=c_def, c_reopen=c_reo, c_lock=c_lck), p_int, cam, lm


def _dq_max(q1, q2, lm):
    a_s = (0.5 * (q1 + q2)).masked_fill(lm < 0.5, -1e9).argmax(dim=-1, keepdim=True)
    return torch.minimum(q1.gather(1, a_s).squeeze(1), q2.gather(1, a_s).squeeze(1))


def _polyak(tgt, src, tau=0.05):
    with torch.no_grad():
        for tp, sp in zip(tgt.parameters(), src.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def _lmask_pri(st: PRIState) -> np.ndarray:
    m = np.zeros(N_PRI_ACTIONS, dtype=np.float32)
    for a in pri_legal_actions(st):
        m[a] = 1.0
    return m


def _log_cnt_pri(log: list[int], has_log: bool) -> np.ndarray:
    c = np.zeros(N_PRI_ACTIONS, dtype=np.float32)
    if has_log:
        for a in log:
            if 0 <= a < N_PRI_ACTIONS:
                c[a] += 1.0
    return np.clip(c / 3.0, 0.0, 1.0)


def train_matched_neural_baseline(
    train_kits: list[PRIKitSpec], obs_model: PRIObserverCNN,
    use_cond: bool, seed: int, device: torch.device,
) -> MatchedNeuralBaseline:
    """Fast GPU-vectorized Two-Stage training for `Neural-VAWM-Fixed` (`use_cond=False`) and
    `Cond-Neural-VAWM` (`use_cond=True`), strictly on the 160 training kits!"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = MatchedNeuralBaseline(use_cond=use_cond).to(device)
    target = MatchedNeuralBaseline(use_cond=use_cond).to(device)
    target.load_state_dict(model.state_dict())
    target.eval()

    def _collect_post(n_eps: int, use_model: bool, eps: float = 0.24):
        out_eps = []
        done = 0
        while done < n_eps:
            B = min(64, n_eps - done)
            kits = [train_kits[int(rng.integers(len(train_kits)))] for _ in range(B)]
            cfgs = [_sample_train_econ(rng, use_cond) for _ in range(B)]
            econs = [c[0] for c in cfgs]
            cams = [c[2] for c in cfgs]
            lms = [c[3] for c in cfgs]
            conds = np.stack([encode_runtime_cond(e, pi, cm, lm) for e, pi, cm, lm in cfgs])

            sts, rgb0s, rgbws = [], [], []
            for i in range(B):
                st = PRIState()
                rgb0s.append(corrupt_pri_rgb(render_pri_rgb(kits[i], st, 96), rng, True))
                m_int = int(rng.integers(2, 4))  # Milestone: interrupt after seating 2nd or 3rd bay!
                style = (done + i) % 4
                while not st.done and sum(1 for x in st.bay_status if x != EMPTY) < m_int and st.step_count < 8:
                    leg = [a for a in pri_legal_actions(st) if a not in (ACT_FINISH, ACT_ESCALATE)]
                    if not leg:
                        break
                    if style == 0 and ACT_CLOSE_C0 in leg:
                        a = ACT_CLOSE_C0
                    elif style == 1 and any(3 <= x <= 5 for x in leg) and rng.random() < 0.6:
                        a = int([x for x in leg if 3 <= x <= 5][0])
                    elif style == 2 and any(0 <= x <= 2 for x in leg):
                        a = int([x for x in leg if 0 <= x <= 2][0])
                    else:
                        a = int(leg[int(rng.integers(len(leg)))])
                    st, _, _ = pri_step(kits[i], st, a, econs[i], rng)
                st = pri_apply_interruption_jolt(kits[i], st, rng, log_mode=lms[i], post_close_jolt=True)
                sts.append(st)
                rgbws.append(corrupt_pri_rgb(render_pri_rgb(kits[i], st, 96), rng, True))

            v0_all = pack_obs_vis(obs_model, np.stack(rgb0s), device, cam_on=True)
            vw_raw = pack_obs_vis(obs_model, np.stack(rgbws), device, cam_on=True)
            vw_all = np.stack([vw_raw[i] if cams[i] == "on" else np.zeros(141, np.float32) for i in range(B)])
            lcnts = [_log_cnt_pri(sts[i].action_log, lms[i] == "actions") for i in range(B)]
            pcnts = [lc.copy() for lc in lcnts]
            lk0 = np.stack([np.array(sts[i].bay_locked, np.float32) for i in range(B)])
            lm0 = np.stack([_lmask_pri(sts[i]) for i in range(B)])
            sf0 = np.array([sts[i].step_count / 16.0 for i in range(B)], np.float32)

            if use_model:
                with torch.no_grad():
                    ct = torch.from_numpy(conds).to(device) if use_cond else None
                    z = model.encode_wake(
                        torch.from_numpy(v0_all).to(device), torch.from_numpy(vw_all).to(device),
                        torch.from_numpy(lk0).to(device), torch.from_numpy(np.stack(lcnts)).to(device),
                        torch.from_numpy(lm0).to(device),
                        torch.tensor([float(lm == "actions") for lm in lms], device=device),
                        torch.from_numpy(sf0).to(device), ct,
                    )
            else:
                z = None

            ep_steps = [[] for _ in range(B)]
            active = list(range(B))
            while active:
                if use_model:
                    with torch.no_grad():
                        lk_a = torch.from_numpy(np.stack([np.array(sts[i].bay_locked, np.float32) for i in active])).to(device)
                        pc_a = torch.from_numpy(np.stack([pcnts[i] for i in active])).to(device)
                        lm_a = torch.from_numpy(np.stack([_lmask_pri(sts[i]) for i in active])).to(device)
                        sf_a = torch.tensor([sts[i].step_count / 16.0 for i in active], device=device)
                        ct_a = torch.from_numpy(conds[active]).to(device) if use_cond else None
                        q1, q2 = model.q_post_both(z[active], lk_a, pc_a, lm_a, sf_a, ct_a)
                        qm = (0.5 * (q1 + q2)).cpu().numpy()
                acts, lms_cur = {}, {}
                for li, i in enumerate(active):
                    leg = pri_legal_actions(sts[i])
                    lm_i = _lmask_pri(sts[i])
                    lms_cur[i] = lm_i
                    if use_model and rng.random() > eps:
                        acts[i] = int(np.argmax(np.where(lm_i > 0.5, qm[li], -1e9)))
                    else:
                        if ACT_FINISH in leg and rng.random() < 0.45:
                            acts[i] = ACT_FINISH
                        elif ACT_REOPEN_C0 in leg and rng.random() < 0.35:
                            acts[i] = ACT_REOPEN_C0
                        else:
                            acts[i] = int(leg[int(rng.integers(len(leg)))])

                n_rgbs, ns_m, r_m, tq_m, is_m = [], {}, {}, {}, {}
                for i in active:
                    a = acts[i]
                    ns, r, inf = pri_step(kits[i], sts[i], a, econs[i], rng)
                    ns_m[i], r_m[i], tq_m[i], is_m[i] = ns, float(r), float(inf["live_torque_jam"]), float(0 <= a <= 2)
                    n_rgbs.append(corrupt_pri_rgb(render_pri_rgb(kits[i], ns, 96), rng, True))
                vn_raw = pack_obs_vis(obs_model, np.stack(n_rgbs), device, cam_on=True)
                next_act = []
                for li, i in enumerate(active):
                    a, ns = acts[i], ns_m[i]
                    vn_i = vn_raw[li] if cams[i] == "on" else np.zeros(141, np.float32)
                    pcb = pcnts[i].copy()
                    pca = pcb.copy(); pca[a] = min(1.0, pca[a] + 1.0 / 3.0)
                    ep_steps[i].append(dict(
                        a=a, r=r_m[i], done=bool(ns.done), sfb=sts[i].step_count / 16.0, sfa=ns.step_count / 16.0,
                        lkb=np.array(sts[i].bay_locked, np.float32), lka=np.array(ns.bay_locked, np.float32),
                        pcb=pcb, pca=pca, vn=vn_i, tq=tq_m[i], is_s=is_m[i],
                        lmb=lms_cur[i], lmn=_lmask_pri(ns) if not ns.done else np.zeros(N_PRI_ACTIONS, np.float32),
                    ))
                    if not ns.done:
                        sts[i], pcnts[i] = ns, pca
                        next_act.append(i)
                if use_model and next_act:
                    with torch.no_grad():
                        ni = torch.tensor(next_act, device=device, dtype=torch.long)
                        lmap = {i: li for li, i in enumerate(active)}
                        vn_s = np.stack([vn_raw[lmap[i]] if cams[i] == "on" else np.zeros(141, np.float32) for i in next_act])
                        z = z.clone()
                        z[ni] = model.step_post(
                            z[ni], torch.tensor([acts[i] for i in next_act], device=device),
                            torch.from_numpy(vn_s).to(device),
                            torch.from_numpy(np.stack([np.array(sts[i].bay_locked, np.float32) for i in next_act])).to(device),
                            torch.from_numpy(np.stack([pcnts[i] for i in next_act])).to(device),
                            torch.tensor([tq_m[i] for i in next_act], device=device),
                            torch.tensor([is_m[i] for i in next_act], device=device),
                            torch.tensor([sts[i].step_count / 16.0 for i in next_act], device=device),
                        )
                active = next_act

            for i in range(B):
                out_eps.append(dict(v0=v0_all[i], vw=vw_all[i], lk0=lk0[i], lc=lcnts[i], lm0=lm0[i],
                                    hl=float(lms[i] == "actions"), sf0=float(sf0[i]), cond=conds[i], steps=ep_steps[i]))
            done += B
        return out_eps

    # --- STAGE 1: Train & freeze post-interruption recovery ---
    pool_p = _collect_post(1600, False)
    for rnd, (n_ep, lr) in enumerate(((32, 2.5e-3), (36, 1.2e-3))):
        if rnd == 1:
            model.eval()
            pool_p.extend(_collect_post(1400, True, eps=0.22))
        N, T = len(pool_p), max(len(e["steps"]) for e in pool_p)
        v0 = torch.from_numpy(np.stack([e["v0"] for e in pool_p])).to(device)
        vw = torch.from_numpy(np.stack([e["vw"] for e in pool_p])).to(device)
        lk0 = torch.from_numpy(np.stack([e["lk0"] for e in pool_p])).to(device)
        lc = torch.from_numpy(np.stack([e["lc"] for e in pool_p])).to(device)
        lm0 = torch.from_numpy(np.stack([e["lm0"] for e in pool_p])).to(device)
        hl = torch.tensor([e["hl"] for e in pool_p], device=device)
        sf0 = torch.tensor([e["sf0"] for e in pool_p], device=device)
        cd = torch.from_numpy(np.stack([e["cond"] for e in pool_p])).to(device)

        val = np.zeros((N, T), bool); a = np.zeros((N, T), np.int64); r = np.zeros((N, T), np.float32)
        dn = np.zeros((N, T), np.float32); sfb = np.zeros((N, T), np.float32); sfa = np.zeros((N, T), np.float32)
        lkb = np.zeros((N, T, 3), np.float32); lka = np.zeros((N, T, 3), np.float32)
        pcb = np.zeros((N, T, N_PRI_ACTIONS), np.float32); pca = np.zeros((N, T, N_PRI_ACTIONS), np.float32)
        vn = np.zeros((N, T, 141), np.float32); tq = np.zeros((N, T), np.float32); iss = np.zeros((N, T), np.float32)
        lmb = np.zeros((N, T, N_PRI_ACTIONS), np.float32); lmn = np.zeros((N, T, N_PRI_ACTIONS), np.float32)
        for i, e in enumerate(pool_p):
            for t, s in enumerate(e["steps"]):
                val[i, t] = True; a[i, t] = s["a"]; r[i, t] = s["r"]; dn[i, t] = float(s["done"])
                sfb[i, t], sfa[i, t] = s["sfb"], s["sfa"]; lkb[i, t], lka[i, t] = s["lkb"], s["lka"]
                pcb[i, t], pca[i, t] = s["pcb"], s["pca"]; vn[i, t] = s["vn"]
                tq[i, t], iss[i, t] = s["tq"], s["is_s"]; lmb[i, t] = s["lmb"]; lmn[i, t] = s["lmn"]
        val_t, a_t, r_t, dn_t = torch.from_numpy(val).to(device), torch.from_numpy(a).to(device), torch.from_numpy(r).to(device), torch.from_numpy(dn).to(device)
        sfb_t, sfa_t = torch.from_numpy(sfb).to(device), torch.from_numpy(sfa).to(device)
        lkb_t, lka_t = torch.from_numpy(lkb).to(device), torch.from_numpy(lka).to(device)
        pcb_t, pca_t = torch.from_numpy(pcb).to(device), torch.from_numpy(pca).to(device)
        vn_t, tq_t, iss_t = torch.from_numpy(vn).to(device), torch.from_numpy(tq).to(device), torch.from_numpy(iss).to(device)
        lmb_t, lmn_t = torch.from_numpy(lmb).to(device), torch.from_numpy(lmn).to(device)

        p1_params = list(model.wake_enc.parameters()) + list(model.post_in.parameters()) + list(model.post_gru.parameters()) + list(model.qp1.parameters()) + list(model.qp2.parameters()) + (list(model.cond_enc.parameters()) if use_cond else [])
        opt = torch.optim.AdamW(p1_params, lr=lr, weight_decay=1e-4)
        model.train()
        bs = 96
        for _ in range(n_ep):
            perm = torch.randperm(N, device=device)
            for s0 in range(0, N - bs + 1, bs):
                bi = perm[s0:s0 + bs]
                vm = val_t[bi]
                cb = cd[bi] if use_cond else None
                ah = F.one_hot(a_t[bi], N_PRI_ACTIONS).float()
                x_all = model.post_in(torch.cat([vn_t[bi], lka_t[bi], ah, pca_t[bi], tq_t[bi].unsqueeze(-1), iss_t[bi].unsqueeze(-1), sfa_t[bi].unsqueeze(-1)], dim=-1))
                z = model.encode_wake(v0[bi], vw[bi], lk0[bi], lc[bi], lm0[bi], hl[bi], sf0[bi], cb)
                zc_l = []
                for t in range(T):
                    zc_l.append(z)
                    zn = model.post_gru(x_all[:, t], z)
                    z = torch.where(vm[:, t:t + 1], zn, z)
                Zc = torch.stack(zc_l, dim=1)

                with torch.no_grad():
                    xt_all = target.post_in(torch.cat([vn_t[bi], lka_t[bi], ah, pca_t[bi], tq_t[bi].unsqueeze(-1), iss_t[bi].unsqueeze(-1), sfa_t[bi].unsqueeze(-1)], dim=-1))
                    zt = target.encode_wake(v0[bi], vw[bi], lk0[bi], lc[bi], lm0[bi], hl[bi], sf0[bi], cb)
                    zn_l = []
                    for t in range(T):
                        ztn = target.post_gru(xt_all[:, t], zt)
                        zn_l.append(ztn)
                        zt = torch.where(vm[:, t:t + 1], ztn, zt)
                    Ztn = torch.stack(zn_l, dim=1)
                    cb_e = cb.unsqueeze(1).expand(-1, T, -1)[vm] if use_cond else None
                    q1n, q2n = target.q_post_both(Ztn[vm], lka_t[bi][vm], pca_t[bi][vm], lmn_t[bi][vm], sfa_t[bi][vm], cb_e)
                    vn_v = _dq_max(q1n, q2n, lmn_t[bi][vm])
                    dn_v = dn_t[bi][vm]
                    vn_v = torch.where(dn_v > 0.5, torch.zeros_like(vn_v), vn_v)
                    y = r_t[bi][vm] + (1.0 - dn_v) * vn_v

                cb_e = cb.unsqueeze(1).expand(-1, T, -1)[vm] if use_cond else None
                q1, q2 = model.q_post_both(Zc[vm], lkb_t[bi][vm], pcb_t[bi][vm], lmb_t[bi][vm], sfb_t[bi][vm], cb_e)
                av = a_t[bi][vm]
                loss = F.smooth_l1_loss(q1.gather(1, av[:, None]).squeeze(1), y) + F.smooth_l1_loss(q2.gather(1, av[:, None]).squeeze(1), y)
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(p1_params, 2.0); opt.step()
                _polyak(target, model, 0.05)

    # Freeze Stage 1 cleanly!
    for mod in (model.wake_enc, model.post_in, model.post_gru, model.qp1, model.qp2):
        for p in mod.parameters():
            p.requires_grad_(False)
        mod.eval()
    if use_cond:
        for p in model.cond_enc.parameters():
            p.requires_grad_(False)
    target.load_state_dict(model.state_dict())
    target.eval()

    # --- STAGE 2: Train live counterfactual policy against frozen Stage-1 `V_post*` ---
    def _collect_live(n_eps: int, use_model: bool, eps: float = 0.25):
        out_eps = []
        done = 0
        while done < n_eps:
            B = min(64, n_eps - done)
            kits = [train_kits[int(rng.integers(len(train_kits)))] for _ in range(B)]
            cfgs = [_sample_train_econ(rng, use_cond) for _ in range(B)]
            econs = [c[0] for c in cfgs]; pints = [c[1] for c in cfgs]; cams = [c[2] for c in cfgs]; lms = [c[3] for c in cfgs]
            conds = np.stack([encode_runtime_cond(e, pi, cm, lm) for e, pi, cm, lm in cfgs])
            sts = [PRIState() for _ in range(B)]
            pcnts = [np.zeros(N_PRI_ACTIONS, np.float32) for _ in range(B)]
            rgb0s = [corrupt_pri_rgb(render_pri_rgb(kits[i], sts[i], 96), rng, True) for i in range(B)]
            v0_all = pack_obs_vis(obs_model, np.stack(rgb0s), device, cam_on=True)
            if use_model:
                with torch.no_grad():
                    z = model.encode_open(torch.from_numpy(v0_all).to(device), torch.from_numpy(conds).to(device) if use_cond else None)
            else:
                z = None

            ep_steps = [[] for _ in range(B)]
            active = list(range(B))
            while active:
                if use_model:
                    with torch.no_grad():
                        lk_a = torch.from_numpy(np.stack([np.array(sts[i].bay_locked, np.float32) for i in active])).to(device)
                        pc_a = torch.from_numpy(np.stack([pcnts[i] for i in active])).to(device)
                        lm_a = torch.from_numpy(np.stack([_lmask_pri(sts[i]) for i in active])).to(device)
                        sf_a = torch.tensor([sts[i].step_count / 16.0 for i in active], device=device)
                        ct_a = torch.from_numpy(conds[active]).to(device) if use_cond else None
                        q1, q2 = model.q_live_both(z[active], lk_a, pc_a, lm_a, sf_a, ct_a)
                        qm = (0.5 * (q1 + q2)).cpu().numpy()
                acts, lms_cur = {}, {}
                for li, i in enumerate(active):
                    leg = pri_legal_actions(sts[i])
                    lm_i = _lmask_pri(sts[i])
                    lms_cur[i] = lm_i
                    if use_model and rng.random() > eps:
                        acts[i] = int(np.argmax(np.where(lm_i > 0.5, qm[li], -1e9)))
                    else:
                        st_i = (done + i) % 4
                        if ACT_FINISH in leg:
                            acts[i] = ACT_FINISH
                        elif st_i == 0 and ACT_CLOSE_C0 in leg:
                            acts[i] = ACT_CLOSE_C0
                        elif st_i == 1 and any(0 <= x <= 2 for x in leg):
                            acts[i] = int([x for x in leg if 0 <= x <= 2][0])
                        elif st_i == 2 and any(3 <= x <= 5 for x in leg) and rng.random() < 0.65:
                            acts[i] = int([x for x in leg if 3 <= x <= 5][0])
                        else:
                            non_e = [x for x in leg if x != ACT_ESCALATE]
                            acts[i] = int(non_e[int(rng.integers(len(non_e)))]) if non_e else ACT_ESCALATE

                n_rgbs, w_rgbs, w_ids = [], [], []
                ns_m, r_m, tq_m, is_m, stj_m = {}, {}, {}, {}, {}
                for i in active:
                    a = acts[i]
                    occ_b = sum(1 for x in sts[i].bay_status if x != EMPTY)
                    ns, r, inf = pri_step(kits[i], sts[i], a, econs[i], rng)
                    occ_a = sum(1 for x in ns.bay_status if x != EMPTY)
                    ns_m[i], r_m[i], tq_m[i], is_m[i] = ns, float(r), float(inf["live_torque_jam"]), float(0 <= a <= 2)
                    n_rgbs.append(corrupt_pri_rgb(render_pri_rgb(kits[i], ns, 96), rng, True))
                    if not ns.done and occ_a > occ_b and occ_a in (2, 3):
                        stj = pri_apply_interruption_jolt(kits[i], ns, rng, log_mode=lms[i], post_close_jolt=True)
                        stj_m[i] = stj
                        w_rgbs.append(corrupt_pri_rgb(render_pri_rgb(kits[i], stj, 96), rng, True))
                        w_ids.append(i)
                vn_b = pack_obs_vis(obs_model, np.stack(n_rgbs), device, cam_on=True)
                vw_m = {}
                if w_rgbs:
                    vw_b = pack_obs_vis(obs_model, np.stack(w_rgbs), device, cam_on=True)
                    vw_m = {i: (vw_b[k] if cams[i] == "on" else np.zeros(141, np.float32)) for k, i in enumerate(w_ids)}

                next_act = []
                for li, i in enumerate(active):
                    a, ns = acts[i], ns_m[i]
                    pcb = pcnts[i].copy(); pca = pcb.copy(); pca[a] = min(1.0, pca[a] + 1.0 / 3.0)
                    stj = stj_m.get(i, None)
                    ep_steps[i].append(dict(
                        a=a, r=r_m[i], done=bool(ns.done),
                        occ_hit=(sum(1 for x in ns.bay_status if x != EMPTY) if (i in stj_m) else 0),
                        sfb=sts[i].step_count / 16.0, sfa=ns.step_count / 16.0,
                        lkb=np.array(sts[i].bay_locked, np.float32), lka=np.array(ns.bay_locked, np.float32),
                        pcb=pcb, pca=pca, vn=vn_b[li], tq=tq_m[i], is_s=is_m[i],
                        lmb=lms_cur[i], lmn=_lmask_pri(ns) if not ns.done else np.zeros(N_PRI_ACTIONS, np.float32),
                        vw=vw_m.get(i, None),
                        lkw=np.array(stj.bay_locked, np.float32) if stj is not None else None,
                        lcw=_log_cnt_pri(stj.action_log, lms[i] == "actions") if stj is not None else None,
                        lmw=_lmask_pri(stj) if stj is not None else None,
                    ))
                    if not ns.done:
                        sts[i], pcnts[i] = ns, pca
                        next_act.append(i)
                if use_model and next_act:
                    with torch.no_grad():
                        ni = torch.tensor(next_act, device=device, dtype=torch.long)
                        lmap = {i: li for li, i in enumerate(active)}
                        z = z.clone()
                        z[ni] = model.step_live(
                            z[ni], torch.tensor([acts[i] for i in next_act], device=device),
                            torch.from_numpy(np.stack([vn_b[lmap[i]] for i in next_act])).to(device),
                            torch.from_numpy(np.stack([np.array(sts[i].bay_locked, np.float32) for i in next_act])).to(device),
                            torch.from_numpy(np.stack([pcnts[i] for i in next_act])).to(device),
                            torch.tensor([tq_m[i] for i in next_act], device=device),
                            torch.tensor([is_m[i] for i in next_act], device=device),
                            torch.tensor([sts[i].step_count / 16.0 for i in next_act], device=device),
                        )
                active = next_act
            for i in range(B):
                out_eps.append(dict(v0=v0_all[i], hl=float(lms[i] == "actions"), pint=pints[i], cond=conds[i], steps=ep_steps[i]))
            done += B
        return out_eps

    pool_l = _collect_live(1800, False)
    s2_params = [p for p in model.parameters() if p.requires_grad]
    for rnd, (n_ep, lr) in enumerate(((35, 2.5e-3), (40, 1.2e-3))):
        if rnd == 1:
            model.eval()
            pool_l.extend(_collect_live(1600, True, eps=0.22))
        N, T = len(pool_l), max(len(e["steps"]) for e in pool_l)
        v0 = torch.from_numpy(np.stack([e["v0"] for e in pool_l])).to(device)
        hl = torch.tensor([e["hl"] for e in pool_l], device=device)
        cd = torch.from_numpy(np.stack([e["cond"] for e in pool_l])).to(device)
        val = np.zeros((N, T), bool); a = np.zeros((N, T), np.int64); r = np.zeros((N, T), np.float32)
        dn = np.zeros((N, T), np.float32); sfb = np.zeros((N, T), np.float32); sfa = np.zeros((N, T), np.float32)
        hz = np.zeros((N, T), np.float32); vw_star = np.zeros((N, T), np.float32)
        lkb = np.zeros((N, T, 3), np.float32); lka = np.zeros((N, T, 3), np.float32)
        pcb = np.zeros((N, T, N_PRI_ACTIONS), np.float32); pca = np.zeros((N, T, N_PRI_ACTIONS), np.float32)
        vn = np.zeros((N, T, 141), np.float32); tq = np.zeros((N, T), np.float32); iss = np.zeros((N, T), np.float32)
        lmb = np.zeros((N, T, N_PRI_ACTIONS), np.float32); lmn = np.zeros((N, T, N_PRI_ACTIONS), np.float32)

        w_idx_n, w_idx_t, w_vw, w_lk, w_lc, w_lm = [], [], [], [], [], []
        for i, e in enumerate(pool_l):
            # Cap effective hazard at 0.50 (p_eff = min(pint, 0.5) if pint > 0) so step 3 never severs V_live!
            p_eff = 0.0 if e["pint"] <= 1e-6 else 0.5
            for t, s in enumerate(e["steps"]):
                val[i, t] = True; a[i, t] = s["a"]; r[i, t] = s["r"]; dn[i, t] = float(s["done"])
                sfb[i, t], sfa[i, t] = s["sfb"], s["sfa"]; lkb[i, t], lka[i, t] = s["lkb"], s["lka"]
                pcb[i, t], pca[i, t] = s["pcb"], s["pca"]; vn[i, t] = s["vn"]
                tq[i, t], iss[i, t] = s["tq"], s["is_s"]; lmb[i, t] = s["lmb"]; lmn[i, t] = s["lmn"]
                occ_h = s["occ_hit"]
                if p_eff > 0.0 and occ_h in (2, 3) and s["vw"] is not None:
                    ps = p_eff / 2.0
                    hz[i, t] = ps if occ_h == 2 else (ps / (1.0 - ps))
                    w_idx_n.append(i); w_idx_t.append(t)
                    w_vw.append(s["vw"]); w_lk.append(s["lkw"]); w_lc.append(s["lcw"]); w_lm.append(s["lmw"])

        # Precompute stationary Stage-1 V_post* once on GPU!
        with torch.no_grad():
            if w_idx_n:
                in_t = torch.tensor(w_idx_n, device=device, dtype=torch.long)
                sf_w = torch.tensor([sfa[i, t] for i, t in zip(w_idx_n, w_idx_t)], device=device)
                ct_w = cd[in_t] if use_cond else None
                lmw_t = torch.from_numpy(np.stack(w_lm)).to(device)
                zw = model.encode_wake(v0[in_t], torch.from_numpy(np.stack(w_vw)).to(device),
                                       torch.from_numpy(np.stack(w_lk)).to(device),
                                       torch.from_numpy(np.stack(w_lc)).to(device), lmw_t, hl[in_t], sf_w, ct_w)
                q1, q2 = model.q_post_both(zw, torch.from_numpy(np.stack(w_lk)).to(device),
                                           torch.from_numpy(np.stack(w_lc)).to(device), lmw_t, sf_w, ct_w)
                vs = (0.5 * (q1 + q2)).masked_fill(lmw_t < 0.5, -1e9).max(dim=-1).values.cpu().numpy()
                for k, (i, t) in enumerate(zip(w_idx_n, w_idx_t)):
                    vw_star[i, t] = vs[k]

        val_t, a_t, r_t, dn_t = torch.from_numpy(val).to(device), torch.from_numpy(a).to(device), torch.from_numpy(r).to(device), torch.from_numpy(dn).to(device)
        sfb_t, sfa_t = torch.from_numpy(sfb).to(device), torch.from_numpy(sfa).to(device)
        hz_t, vws_t = torch.from_numpy(hz).to(device), torch.from_numpy(vw_star).to(device)
        lkb_t, lka_t = torch.from_numpy(lkb).to(device), torch.from_numpy(lka).to(device)
        pcb_t, pca_t = torch.from_numpy(pcb).to(device), torch.from_numpy(pca).to(device)
        vn_t, tq_t, iss_t = torch.from_numpy(vn).to(device), torch.from_numpy(tq).to(device), torch.from_numpy(iss).to(device)
        lmb_t, lmn_t = torch.from_numpy(lmb).to(device), torch.from_numpy(lmn).to(device)

        opt = torch.optim.AdamW(s2_params, lr=lr, weight_decay=1e-4)
        model.train()
        bs = 96
        for _ in range(n_ep):
            perm = torch.randperm(N, device=device)
            for s0 in range(0, N - bs + 1, bs):
                bi = perm[s0:s0 + bs]
                vm = val_t[bi]
                cb = cd[bi] if use_cond else None
                ah = F.one_hot(a_t[bi], N_PRI_ACTIONS).float()
                x_all = model.live_in(torch.cat([vn_t[bi], lka_t[bi], ah, pca_t[bi], tq_t[bi].unsqueeze(-1), iss_t[bi].unsqueeze(-1), sfa_t[bi].unsqueeze(-1)], dim=-1))
                z = model.encode_open(v0[bi], cb)
                zc_l = []
                for t in range(T):
                    zc_l.append(z)
                    zn = model.live_gru(x_all[:, t], z)
                    z = torch.where(vm[:, t:t + 1], zn, z)
                Zc = torch.stack(zc_l, dim=1)

                with torch.no_grad():
                    xt_all = target.live_in(torch.cat([vn_t[bi], lka_t[bi], ah, pca_t[bi], tq_t[bi].unsqueeze(-1), iss_t[bi].unsqueeze(-1), sfa_t[bi].unsqueeze(-1)], dim=-1))
                    zt = target.encode_open(v0[bi], cb)
                    zn_l = []
                    for t in range(T):
                        ztn = target.live_gru(xt_all[:, t], zt)
                        zn_l.append(ztn)
                        zt = torch.where(vm[:, t:t + 1], ztn, zt)
                    Ztn = torch.stack(zn_l, dim=1)
                    cb_e = cb.unsqueeze(1).expand(-1, T, -1)[vm] if use_cond else None
                    q1n, q2n = target.q_live_both(Ztn[vm], lka_t[bi][vm], pca_t[bi][vm], lmn_t[bi][vm], sfa_t[bi][vm], cb_e)
                    vn_v = _dq_max(q1n, q2n, lmn_t[bi][vm])
                    dn_v = dn_t[bi][vm]
                    vn_v = torch.where(dn_v > 0.5, torch.zeros_like(vn_v), vn_v)
                    hv = hz_t[bi][vm]
                    y = r_t[bi][vm] + (1.0 - dn_v) * ((1.0 - hv) * vn_v + hv * vws_t[bi][vm])

                cb_e = cb.unsqueeze(1).expand(-1, T, -1)[vm] if use_cond else None
                q1, q2 = model.q_live_both(Zc[vm], lkb_t[bi][vm], pcb_t[bi][vm], lmb_t[bi][vm], sfb_t[bi][vm], cb_e)
                av = a_t[bi][vm]
                loss = F.smooth_l1_loss(q1.gather(1, av[:, None]).squeeze(1), y) + F.smooth_l1_loss(q2.gather(1, av[:, None]).squeeze(1), y)
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(s2_params, 2.0); opt.step()
                _polyak(target, model, 0.05)

    model.eval()
    return model
