"""Compositional Object-Centric Post-Reset Identifiability (`Slot-PRI-WM`) on the unmodified
Two-Cover Benchmark (`verifiable_exec/pri_compositional.py`, splits 80000 / 81000 / 82000).

Key Architectural Comparison (all sharing the EXACT SAME frozen high-resolution `SlotObserver`,
trained strictly on the 200 seen-combination training kits with 0% opposing `(hides, reveals)` pairs!):
  1. `Slot-PRI-WM` (Ours): Shared local per-station encoder + shared check-channel head predicting
     each bay's 2x3 post-reset report distribution strictly from its own local 48x48 station crop
     + local cover pose (ZERO costs, ZERO prices, ZERO cover-type labels!).
  2. `Global-PRI-WM` (Ablation): Whole-frame pooled CNN predicting all 4 bays' check channels from
     one global workbench embedding (identical training data, identical frozen observer, identical
     runtime planner — directly isolates compositional slot factorization!).
  3. `Cond-Neural-VAWM-2C` (Direct Global): Cost-and-camera-conditioned whole-frame neural baseline.
  4. `Slot-Direct-2C` (Direct Factorized): Cost-and-camera-conditioned per-slot neural baseline
     trained over randomized costs `(defect, reopen, lock, cam)` (isolates check-channel
     factorization from slot spatial factorization!).
  5. `PRI-NoCheck-2C`, `Verify-and-Log-2C`, `Recover-Only-2C`, and `Oracle-PRI-2C`.

Strict protocol: train 3 seeds strictly on `train` (200 kits), validate & freeze on `val` (48 kits),
then evaluate ONCE on `test` (72 unseen kits, including 36 unseen opposing `(hides, reveals)` pairs!).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from verifiable_exec import pri_compositional as bench
from verifiable_exec.pri_baselines_extra import save_json, digest
from verifiable_exec.eval_benchmark import paired_kit_bootstrap_ci

OUT = Path("docs/evidence/pri-wm")
WEIGHTS = OUT / "slot_2cover_models"
POSES = list(itertools.product(range(2), repeat=2))
SEEDS = (6211, 6212, 6213)
POLICIES = (
    "Slot-PRI-WM",
    "Global-PRI-WM",
    "PRI-NoCheck-2C",
    "Slot-Direct-2C",
    "Cond-Neural-2C",
    "Verify-and-Log-2C",
    "Recover-Only-2C",
    "Oracle-PRI-2C",
)
METRICS = ("ret", "defects", "reopens", "locks", "travel", "repairs", "steps", "joint_correct")
TRIALS = 8


def _quadrants(x: torch.Tensor) -> torch.Tensor:
    """Split `(B, 3, 96, 96)` into 4 clean `(B, 4, 3, 48, 48)` station quadrants
    matching the 4 fixed workbench quadrants `(TL=0, TR=1, BL=2, BR=3)`."""
    q0 = x[:, :, 0:48, 0:48]
    q1 = x[:, :, 0:48, 48:96]
    q2 = x[:, :, 48:96, 0:48]
    q3 = x[:, :, 48:96, 48:96]
    return torch.stack([q0, q1, q2, q3], dim=1)


class _LocalStem(nn.Module):
    """High-resolution local 48x48 RGB encoder with BatchNorm + parallel Avg/Max pooling so small
    5x4 indicator flags and parked indicator dots are preserved cleanly without blurring!"""
    def __init__(self, d_out: int = 96):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=1, padding=1), nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 40, 3, stride=2, padding=1), nn.BatchNorm2d(40), nn.SiLU(),  # 24x24
            nn.Conv2d(40, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.SiLU(),  # 12x12
            nn.Conv2d(64, 80, 3, stride=2, padding=1), nn.BatchNorm2d(80), nn.SiLU(),  # 6x6
        )
        self.avg_p = nn.AdaptiveAvgPool2d((2, 2))
        self.max_p = nn.AdaptiveMaxPool2d((2, 2))
        self.fc = nn.Sequential(nn.Linear(80 * 8, d_out), nn.LayerNorm(d_out), nn.SiLU())

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        fm = self.conv(q)
        return self.fc(torch.cat([self.avg_p(fm).flatten(1), self.max_p(fm).flatten(1)], dim=-1))


class SlotObserverNet(nn.Module):
    """Shared per-station observer reading each 48x48 quadrant -> raw 3-class (EMPTY, SEATED, JAMMED).
    NO human UNREADABLE labels supplied: UNREADABLE emerges from confidence threshold tau_read=0.78!"""
    def __init__(self):
        super().__init__()
        self.stem = _LocalStem(96)
        self.head = nn.Linear(96, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        qs = _quadrants(x).reshape(B * 4, 3, 48, 48)
        return self.head(self.stem(qs)).view(B, 4, 3)


class SlotCheckNet(nn.Module):
    """Compositional object-centric post-reset check-report predictor (`Slot-PRI-WM`):
    predicts each bay's 2x3 check channel strictly from its OWN local 48x48 opening quadrant
    and its OWN cover pose bit `c_i in {0, 1}`! ZERO costs, ZERO cover labels!"""
    def __init__(self):
        super().__init__()
        self.stem = _LocalStem(96)
        self.head = nn.Sequential(
            nn.Linear(96 + 1, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, 2 * 3),
        )

    def forward(self, x: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        qs = _quadrants(x).reshape(B * 4, 3, 48, 48)
        emb = self.stem(qs).view(B, 4, 96)
        p4 = F.pad(poses, (0, 2)).unsqueeze(-1)  # (B, 4, 1)
        return self.head(torch.cat([emb, p4], dim=-1)).view(B, 4, 2, 3)


class GlobalCheckNet(nn.Module):
    """Whole-frame global pooled ablation (`Global-PRI-WM`): identical capacity & training data,
    but pools the ENTIRE 96x96 workbench into one global vector before predicting all 4 bays'
    check channels (tests whether whole-bench entanglement breaks unseen opposing pairs!)."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 80, 3, stride=2, padding=1), nn.BatchNorm2d(80), nn.SiLU(),
            nn.Conv2d(80, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.SiLU(),
        )
        self.avg_p = nn.AdaptiveAvgPool2d((2, 2))
        self.max_p = nn.AdaptiveMaxPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Linear(96 * 5 + 2, 160), nn.LayerNorm(160), nn.SiLU(),
            nn.Linear(160, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 4 * 2 * 3),
        )

    def forward(self, x: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
        fm = self.conv(x)
        g = torch.cat([self.avg_p(fm).flatten(1), self.max_p(fm).flatten(1), poses], dim=-1)
        return self.head(g).view(-1, 4, 2, 3)


class GlobalDirectNet(nn.Module):
    """Whole-frame cost- & camera-conditioned neural comparator (`Cond-Neural-2C`) predicting
    expected cost of all 9 joint work orders directly from opening RGB + runtime price vector."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 80, 3, stride=2, padding=1), nn.BatchNorm2d(80), nn.SiLU(),
            nn.Conv2d(80, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.SiLU(),
        )
        self.avg_p = nn.AdaptiveAvgPool2d((2, 2))
        self.max_p = nn.AdaptiveMaxPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Linear(96 * 5 + 4, 160), nn.LayerNorm(160), nn.SiLU(),
            nn.Linear(160, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 9),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        fm = self.conv(x)
        g = torch.cat([self.avg_p(fm).flatten(1), self.max_p(fm).flatten(1), cond], dim=-1)
        return self.head(g)


class SlotDirectNet(nn.Module):
    """Per-slot cost- & camera-conditioned neural comparator (`Slot-Direct-2C`): shares the exact
    same local quadrant inductive bias as `Slot-PRI-WM`, but predicts per-bay action costs directly
    from `(local_quadrant, price_vector)` instead of factorizing through check channels!"""
    def __init__(self):
        super().__init__()
        self.stem = _LocalStem(96)
        self.head = nn.Sequential(
            nn.Linear(96 + 4, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, 3),  # costs for (EARLY, DEFER, LOCK)
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        qs = _quadrants(x)[:, :2].reshape(B * 2, 3, 48, 48)
        emb = self.stem(qs).view(B, 2, 96)
        c2 = cond.unsqueeze(1).expand(-1, 2, -1)
        return self.head(torch.cat([emb, c2], dim=-1))  # (B, 2, 3)


def _to_t(imgs: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device) / 255.0


@torch.no_grad()
def read_obs(obs: SlotObserverNet, frames: np.ndarray, device: torch.device, tau: float = 0.78) -> np.ndarray:
    probs = obs(_to_t(frames, device)).softmax(-1).cpu().numpy()
    v = probs[:, :, 1:]  # (B, 4, 2): SEATED, JAMMED
    denom = np.maximum(1e-10, v.sum(-1))
    return np.where((denom > 0.55) & (v.max(-1) / denom >= tau), v.argmax(-1), bench.UNREAD)


def cond_vec(cfg: tuple) -> list[float]:
    return [cfg[0] / 30.0, cfg[1] / 4.0, cfg[2] / 3.0, float(cfg[3])]


def _fit_net(net: nn.Module, imgs: np.ndarray, y: np.ndarray, rng: np.random.Generator,
             device: torch.device, extra: np.ndarray | None = None,
             is_reg: bool = False, epochs: int = 24, bs: int = 128, lr: float = 2.5e-3):
    net.to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    N = len(imgs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, N // bs), eta_min=1e-4)
    for _ in range(epochs):
        perm = rng.permutation(N)
        for s0 in range(0, N - bs + 1, bs):
            idx = perm[s0:s0 + bs]
            xb = _to_t(imgs[idx], device)
            yb = torch.from_numpy(y[idx]).to(device)
            eb = torch.from_numpy(extra[idx]).float().to(device) if extra is not None else None
            pred = net(xb) if eb is None else net(xb, eb)
            loss = F.smooth_l1_loss(pred, yb.float()) if is_reg else F.cross_entropy(pred.reshape(-1, 3), yb.long().reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
    return net.eval()


def train_seed(seed: int, device: torch.device) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    kits = bench.kits("train")

    # 1. Train frozen high-resolution SlotObserverNet strictly on 200 training kits (0% opposing!)
    obs_imgs, obs_y = [], []
    for kit in kits:
        for _ in range(48):
            st = rng.choice([-1, 0, 1], 4, p=[0.14, 0.43, 0.43])
            pose = rng.integers(2, size=2)
            obs_imgs.append(bench.noisy(bench.render(kit, st, pose), rng))
            obs_y.append(st + 1)
    obs = _fit_net(SlotObserverNet(), np.stack(obs_imgs), np.stack(obs_y), rng, device, epochs=24)
    del obs_imgs, obs_y

    # 2. Collect matched counterfactual SEATED vs JAMMED wake-up observer reports on the 200 train kits
    openings, poses, targets = [], [], []
    direct_imgs, prices, costs_joint, costs_slot = [], [], [], []
    for kit in kits:
        counts = np.zeros((4, 2, 2, 3))
        for pose in POSES:
            for _ in range(8):
                base = rng.integers(2, size=4)
                frames = np.stack([bench.noisy(bench.render(kit, s, pose), rng) for s in (base, 1 - base)])
                rep = read_obs(obs, frames, device)
                tgt = np.empty((4, 2), dtype=np.int64)
                for i in range(4):
                    tgt[i, base[i]], tgt[i, 1 - base[i]] = rep[:, i]
                    st_c = pose[i] if i < 2 else 0
                    counts[i, st_c, 0, tgt[i, 0]] += 1
                    counts[i, st_c, 1, tgt[i, 1]] += 1
                openings.append(bench.noisy(bench.render(kit, [-1] * 4, (0, 0)), rng))
                poses.append(pose)
                targets.append(tgt)
        ch = (counts + 0.05) / (counts.sum(-1, keepdims=True) + 0.15)
        for _ in range(32):
            cfg = (float(rng.uniform(8.0, 28.0)), float(rng.uniform(1.2, 3.6)),
                   float(rng.uniform(1.3, 2.5)), bool(rng.integers(2)))
            ls = [bench.work_losses(ch[i], cfg) for i in range(2)]
            costs_joint.append([ls[0][a] + ls[1][b] for a, b in bench.ORDERS])
            costs_slot.append(np.stack([ls[0], ls[1]], axis=0))
            prices.append(cond_vec(cfg))
            direct_imgs.append(bench.noisy(bench.render(kit, [-1] * 4, (0, 0)), rng))

    op_arr = np.stack(openings)
    ps_arr = np.array(poses, dtype=np.float32)
    tg_arr = np.stack(targets)
    di_arr = np.stack(direct_imgs)
    pr_arr = np.array(prices, dtype=np.float32)
    cj_arr = np.array(costs_joint, dtype=np.float32)
    cs_arr = np.stack(costs_slot).astype(np.float32)

    slot_chk = _fit_net(SlotCheckNet(), op_arr, tg_arr, rng, device, extra=ps_arr, epochs=26)
    glob_chk = _fit_net(GlobalCheckNet(), op_arr, tg_arr, rng, device, extra=ps_arr, epochs=26)
    slot_dir = _fit_net(SlotDirectNet(), di_arr, cs_arr, rng, device, extra=pr_arr, is_reg=True, epochs=26)
    glob_dir = _fit_net(GlobalDirectNet(), di_arr, cj_arr, rng, device, extra=pr_arr, is_reg=True, epochs=26)

    flat = np.eye(3, dtype=np.float32)[tg_arr].mean(0)  # (4, 2, 3)

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for name, net in (
        ("observer", obs), ("slot_check", slot_chk), ("global_check", glob_chk),
        ("slot_direct", slot_dir), ("global_direct", glob_dir),
    ):
        torch.save(net.state_dict(), WEIGHTS / f"{name}_{seed}.pt")
    np.save(WEIGHTS / f"flat_{seed}.npy", flat)
    return dict(
        seed=seed, elapsed_sec=round(time.time() - t0, 1),
        params=dict(
            observer=sum(p.numel() for p in obs.parameters()),
            slot_check=sum(p.numel() for p in slot_chk.parameters()),
            global_check=sum(p.numel() for p in glob_chk.parameters()),
            slot_direct=sum(p.numel() for p in slot_dir.parameters()),
            global_direct=sum(p.numel() for p in glob_dir.parameters()),
        ),
    )


def _load_frozen(seed: int, device: torch.device):
    mods = []
    for name, cls in (
        ("observer", SlotObserverNet),
        ("slot_check", SlotCheckNet),
        ("global_check", GlobalCheckNet),
        ("slot_direct", SlotDirectNet),
        ("global_direct", GlobalDirectNet),
    ):
        m = cls().to(device)
        m.load_state_dict(torch.load(WEIGHTS / f"{name}_{seed}.pt", map_location=device, weights_only=True))
        m.eval()
        mods.append(m)
    return (*mods, np.load(WEIGHTS / f"flat_{seed}.npy"))


def _ideal(kit: bench.Kit) -> np.ndarray:
    ch = np.zeros((4, 2, 2, 3), dtype=np.float32)
    for i in range(4):
        for pose in (0, 1):
            blind = i < 2 and ((kit.covers[i] == bench.HIDES and pose) or (kit.covers[i] == bench.REVEALS and not pose))
            ch[i, pose] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]] if blind else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    return ch


@torch.no_grad()
def audit_observer_and_check(split: str, device: torch.device) -> dict:
    kits = bench.kits(split)
    rng = np.random.default_rng(77000)
    obs, slot_chk, glob_chk, _, _, _ = _load_frozen(SEEDS[0], device)
    out = {}
    for gname, filt in (
        ("seen_pairs", lambda k: k.covers in bench.SEEN),
        ("unseen_opposing", lambda k: k.covers in bench.OPPOSING),
    ):
        sub = [k for k in kits if filt(k)]
        l1_slot, l1_glob, obs_acc = [], [], []
        for kit in sub:
            ex = _ideal(kit)
            op = bench.noisy(bench.render(kit, [-1] * 4, (0, 0)), rng)
            op_b = np.stack([op] * 2)
            ps_b = torch.tensor([[0.0, 0.0], [1.0, 1.0]], device=device)
            fs = slot_chk(_to_t(op_b, device), ps_b).softmax(-1).cpu().numpy()  # (2, 4, 2, 3)
            fg = glob_chk(_to_t(op_b, device), ps_b).softmax(-1).cpu().numpy()
            for bay in (0, 1):
                for pose in (0, 1):
                    # Empirical observer on 4 seated/jammed renders
                    st_ok = [0, 0, 0, 0]
                    st_jm = [0, 0, 0, 0]; st_jm[bay] = 1
                    p_t = (pose, pose)
                    r_ok = read_obs(obs, np.stack([bench.noisy(bench.render(kit, st_ok, p_t), rng) for _ in range(4)]), device)[:, bay]
                    r_jm = read_obs(obs, np.stack([bench.noisy(bench.render(kit, st_jm, p_t), rng) for _ in range(4)]), device)[:, bay]
                    emp = np.array([[np.mean(r_ok == c) for c in range(3)], [np.mean(r_jm == c) for c in range(3)]])
                    l1_slot.append(0.5 * float(np.abs(fs[pose, bay] - emp).sum()))
                    l1_glob.append(0.5 * float(np.abs(fg[pose, bay] - emp).sum()))
                    if ex[bay, pose, 0, 2] < 0.5:  # readable bay
                        obs_acc.append(0.5 * (emp[0, 0] + emp[1, 1]))
        out[gname] = dict(
            n_kits=len(sub),
            obs_readable_acc=round(float(np.mean(obs_acc)), 4),
            slot_check_l1=round(float(np.mean(l1_slot)), 4),
            global_check_l1=round(float(np.mean(l1_glob)), 4),
        )
    return out


@torch.no_grad()
def evaluate(split: str, device: torch.device) -> dict:
    path = OUT / f"pri_slot_2cover_{split}.json"
    hashes = {p.name: digest(p) for p in sorted(WEIGHTS.iterdir())}
    if split == "test":
        val = json.loads((OUT / "pri_slot_2cover_val.json").read_text(encoding="utf-8"))
        assert hashes == val["sha256"], "Frozen weight hash mismatch between val and test!"
        assert digest(Path(__file__)) == val["runner_sha256"], "Runner changed after val freeze!"

    kits = bench.kits(split)
    audit = audit_observer_and_check(split, device)
    print(f"  Channel audit ({split}): {audit}", flush=True)

    # Accumulate kit-level scores for paired kit-clustered 95% CIs
    n_k = len(kits)
    reg_names = list(bench.REGIMES.keys())
    per_pol = {rn: {pn: [] for pn in POLICIES} for rn in reg_names}
    kit_ret = {rn: {pn: np.zeros((len(SEEDS), n_k)) for pn in POLICIES} for rn in reg_names}
    kit_jnt = {rn: {pn: np.zeros((len(SEEDS), n_k)) for pn in POLICIES} for rn in reg_names}
    is_unseen = np.array([k.covers in bench.OPPOSING for k in kits], dtype=bool)

    for si, seed in enumerate(SEEDS):
        obs, slot_chk, glob_chk, slot_dir, glob_dir, flat = _load_frozen(seed, device)
        ps_2 = torch.tensor([[0.0, 0.0], [1.0, 1.0]], device=device)
        flat_m = np.repeat(flat[:, None], 2, axis=1)  # (4, 2, 2, 3)

        for ki, kit in enumerate(kits):
            ex = _ideal(kit)
            acc_r = {rn: {pn: [] for pn in POLICIES} for rn in reg_names}
            acc_j = {rn: {pn: [] for pn in POLICIES} for rn in reg_names}
            for tr in range(TRIALS):
                rng = np.random.default_rng(kit.id * 100 + tr)
                opening = bench.noisy(bench.render(kit, [-1] * 4, (0, 0)), rng)
                truth = (rng.random(4) < [bench.RISK, bench.RISK, 0.0, 0.0]).astype(int)

                op_t2 = _to_t(np.stack([opening, opening]), device)
                ch_slot = slot_chk(op_t2, ps_2).softmax(-1).cpu().numpy().transpose(1, 0, 2, 3)  # (4, 2, 2, 3)
                ch_glob = glob_chk(op_t2, ps_2).softmax(-1).cpu().numpy().transpose(1, 0, 2, 3)

                frames = []
                for order in bench.ORDERS:
                    st = truth.copy()
                    for i, a in enumerate(order):
                        if a == bench.LOCK:
                            st[i] = 0
                    fr = bench.render(kit, st, [a != bench.DEFER for a in order])
                    frames.append(bench.noisy(fr, np.random.default_rng(kit.id * 100 + tr + 9000000)))
                readings = read_obs(obs, np.stack(frames), device)  # (9, 4)
                op_t1 = _to_t(opening[None], device)

                for rn, cfg in bench.REGIMES.items():
                    ct = torch.tensor([cond_vec(cfg)], dtype=torch.float32, device=device)
                    o_slot = tuple(int(bench.work_losses(ch_slot[i], cfg).argmin()) for i in range(2))
                    o_glob = tuple(int(bench.work_losses(ch_glob[i], cfg).argmin()) for i in range(2))
                    o_nchk = tuple(int(bench.work_losses(flat_m[i], cfg).argmin()) for i in range(2))
                    sd_c = slot_dir(op_t1, ct)[0].cpu().numpy()  # (2, 3)
                    o_sdir = (int(sd_c[0].argmin()), int(sd_c[1].argmin()))
                    o_gdir = bench.ORDERS[int(glob_dir(op_t1, ct)[0].argmin().item())]
                    o_orac = tuple(int(bench.work_losses(ex[i], cfg).argmin()) for i in range(2))

                    orders = (o_slot, o_glob, o_nchk, o_sdir, o_gdir, (0, 0), (0, 0), o_orac)
                    mats = (ch_slot, ch_glob, flat_m, ch_slot, ch_glob, ch_slot, ch_slot, ex)
                    for pi, (pn, order, mat) in enumerate(zip(POLICIES, orders, mats)):
                        rep = readings[bench.ORDERS.index(order)].copy()
                        if pn == "Oracle-PRI-2C":
                            for i in range(2):
                                rep[i] = ex[i, int(order[i] != bench.DEFER), truth[i] if order[i] != bench.LOCK else 0].argmax()
                        m, _ = bench.execute(order, cfg, truth, rep, mat, trust_log=(pn == "Verify-and-Log-2C"))
                        jnt = int(order == tuple(bench.DEFER if t == bench.HIDES else bench.EARLY for t in kit.covers))
                        m["joint_correct"] = jnt
                        m["unseen"] = bool(is_unseen[ki])
                        per_pol[rn][pn].append(m)
                        acc_r[rn][pn].append(m["ret"])
                        acc_j[rn][pn].append(jnt)
            for rn in reg_names:
                for pn in POLICIES:
                    kit_ret[rn][pn][si, ki] = float(np.mean(acc_r[rn][pn]))
                    kit_jnt[rn][pn][si, ki] = float(np.mean(acc_j[rn][pn]))

    # Summarize all / seen / unseen with paired kit-clustered 95% CIs!
    summary = {}
    for part, mask in (("all", np.ones(n_k, bool)), ("seen", ~is_unseen), ("unseen", is_unseen)):
        summary[part] = {}
        for rn in reg_names:
            pol_d = {}
            for pn in POLICIES:
                sub = [r for r in per_pol[rn][pn] if (part == "all" or (r["unseen"] if part == "unseen" else not r["unseen"]))]
                pol_d[pn] = {mk: round(float(np.mean([r[mk] for r in sub])), 4) for mk in METRICS}
                pol_d[pn]["per_seed_ret"] = [round(float(kit_ret[rn][pn][si, mask].mean()), 4) for si in range(len(SEEDS))]
            km_r = {pn: kit_ret[rn][pn][:, mask].mean(axis=0) for pn in POLICIES}
            km_j = {pn: kit_jnt[rn][pn][:, mask].mean(axis=0) for pn in POLICIES}
            cis = {
                f"slot_minus_{op}": dict(
                    ret=paired_kit_bootstrap_ci(km_r["Slot-PRI-WM"], km_r[op], seed=901 + oi),
                    joint=paired_kit_bootstrap_ci(km_j["Slot-PRI-WM"], km_j[op], seed=951 + oi),
                )
                for oi, op in enumerate(("Global-PRI-WM", "PRI-NoCheck-2C", "Slot-Direct-2C", "Cond-Neural-2C", "Recover-Only-2C", "Oracle-PRI-2C"))
            }
            summary[part][rn] = dict(policies=pol_d, paired_cis=cis)

    doc = dict(
        split=split, n_kits=n_k, n_unseen=int(is_unseen.sum()), n_seeds=len(SEEDS), trials=TRIALS,
        audit=audit, summary=summary, sha256=hashes,
        runner_sha256=digest(Path(__file__)), env_sha256=digest(Path(bench.__file__)),
        pixel_proofs=bench.occlusion_proofs(split),
    )
    save_json(path, doc)
    print(f"\n=== Slot-PRI-WM Two-Cover Summary ({split.upper()}, UNSEEN OPPOSING PAIRS n={int(is_unseen.sum())}) ===", flush=True)
    for rn in reg_names:
        p = summary["unseen"][rn]["policies"]
        print(f"  [{rn:16s}]", flush=True)
        for pn in POLICIES:
            d = p[pn]
            print(f"    {pn:18s}: ret={d['ret']:+5.2f} | joint={d['joint_correct']*100:5.1f}% | def={d['defects']*100:4.1f}% | reo={d['reopens']:.2f} | lck={d['locks']:.2f}", flush=True)
    return doc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "val", "test"])
    stage = p.parse_args().stage
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Slot-PRI-WM Two-Cover ({stage.upper()}, device={dev}) ===", flush=True)
    if stage == "train":
        for seed in SEEDS:
            info = train_seed(seed, dev)
            print(f"  Trained seed {seed} in {info['elapsed_sec']}s | params={info['params']}", flush=True)
    else:
        evaluate(stage, dev)


if __name__ == "__main__":
    main()
