"""Visual World Model (`BenchVisionNet`) for Afterimage-VE (Verifiable Execution).

Reads uncropped 96x96x3 noisy RGB frames (ZERO bay coordinates, ZERO socket risk scalars,
ZERO cover-occlusion tables supplied!) and predicts:
  1. Per-bay observable visual status (`EMPTY`, `SEATED`, `JAMMED`, `POPPED`, `OCCLUDED_OPAQUE`)
     and cover closed states (`cover_closed[0..1]`) from any single frame I_t.
  2. From the opening bench image I_0 (trained strictly from observed interaction rollouts on
     the 160 training kits):
       - Silent-jam risk prior p_jam_hat[0..2] (trained from binary seat outcomes, NOT scalars!)
       - Cover occlusion matrix cover_occludes_hat[2, 3] (does closing cover c hide bay i?)
       - Witness-notch visibility matrix notch_preserves_hat[2, 3]
       - Stacked dependency probability stacked_hat[1] (does Bay 2 require Cover 0 closed first?)

Trains 3 independent seeds (3101, 3102, 3103) strictly on the 160 training kits under
`clean` and `noisy_dim` RGB, then calibrates each seed's REAL empirical visual confusion
channel (`VisualChannelCal`) strictly on the 40 disjoint validation kits (ZERO test contact!).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from verifiable_exec.env import (
    KitSpec, AssemblyState, get_split_kits,
    EMPTY, SEATED, JAMMED, POPPED,
    MODE_NONE, MODE_FAST, MODE_WITNESS,
    P_JAM_BY_SOCKET,
    bay_is_covered, bay_witness_visible_through_cover,
)
from verifiable_exec.render import render_state_rgb, corrupt_camera_rgb
from verifiable_exec.planner import VisualChannelCal, WorldModelSpec

OUT = Path("docs/evidence/verifiable-exec")
MODELS_DIR = OUT / "models"

# Visual status label space for per-bay visual classifier (5 classes)
VIS_EMPTY = 0
VIS_SEATED = 1
VIS_JAMMED = 2
VIS_POPPED = 3
VIS_OCCLUDED = 4


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def true_visual_bay_label(kit: KitSpec, st: AssemblyState, bay: int) -> int:
    """Observable visual class of bay `bay` from pixels alone.

    Crucially, beneath a closed opaque cover (or notched cover with seat_fast), SEATED and
    JAMMED produce identical pixels -> both map to `VIS_OCCLUDED` (zero supervision leak!).
    """
    if bay_is_covered(kit, st, bay) and not bay_witness_visible_through_cover(kit, st, bay):
        return VIS_OCCLUDED
    s = st.bay_status[bay]
    if s == EMPTY:
        return VIS_EMPTY
    if s == SEATED:
        return VIS_SEATED
    if s == JAMMED:
        return VIS_JAMMED
    return VIS_POPPED


class BenchVisionNet(nn.Module):
    """Uncropped 96x96x3 CoordConv visual world model (~215K params, zero supplied coords)."""
    def __init__(self):
        super().__init__()
        # Register static normalized (x, y) coordinate channels for uncropped spatial awareness
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 96),
            torch.linspace(-1.0, 1.0, 96),
            indexing="ij",
        )
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0).unsqueeze(0))  # (1, 2, 96, 96)

        self.conv = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=3, stride=2, padding=1),   # 48x48
            nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 40, kernel_size=3, stride=2, padding=1),  # 24x24
            nn.BatchNorm2d(40), nn.SiLU(),
            nn.Conv2d(40, 56, kernel_size=3, stride=2, padding=1),  # 12x12
            nn.BatchNorm2d(56), nn.SiLU(),
            nn.Conv2d(56, 72, kernel_size=3, stride=2, padding=1),  # 6x6
            nn.BatchNorm2d(72), nn.SiLU(),
            nn.Conv2d(72, 64, kernel_size=3, padding=1),            # 6x6
            nn.BatchNorm2d(64), nn.SiLU(),
        )
        # Preserve coarse 3x3 spatial layout (64 * 9 = 576 dims) so bay left/mid/right & cover tray stay distinct!
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        self.fc = nn.Sequential(
            nn.Linear(64 * 9, 160),
            nn.SiLU(),
            nn.Linear(160, 128),
            nn.SiLU(),
        )
        # Head 1: Per-frame observable state
        self.bay_vis_head = nn.Linear(128, 3 * 5)   # (B, 3, 5)
        self.cover_head = nn.Linear(128, 2)         # (B, 2)
        # Head 2: Opening-bench world-model affordances & empirical jam risk
        self.risk_head = nn.Linear(128, 3)          # (B, 3) -> P(jam | opening frame)
        self.occ_head = nn.Linear(128, 6)           # (B, 2, 3) -> P(cover c occludes bay i)
        self.notch_head = nn.Linear(128, 6)         # (B, 2, 3) -> P(witness visible under cover c)
        self.stack_head = nn.Linear(128, 1)         # (B, 1) -> P(bay 2 stacked on cover 0)

    def extract_embedding(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Return the 128-dim visual representation before task heads (used by Neural-VAWM)."""
        B = rgb_01.shape[0]
        cg = self.coord_grid.expand(B, -1, -1, -1)
        h = self.conv(torch.cat([rgb_01, cg], dim=1))
        return self.fc(self.pool(h).flatten(1))

    def forward(self, rgb_01: torch.Tensor) -> dict[str, torch.Tensor]:
        B = rgb_01.shape[0]
        feat = self.extract_embedding(rgb_01)
        return dict(
            feat=feat,
            bay_vis=self.bay_vis_head(feat).view(B, 3, 5),
            cover=self.cover_head(feat),
            risk=self.risk_head(feat),
            occ=self.occ_head(feat).view(B, 2, 3),
            notch=self.notch_head(feat).view(B, 2, 3),
            stacked=self.stack_head(feat).squeeze(-1),
        )


def _sample_random_state(kit: KitSpec, rng: np.random.Generator, force_opening: bool = False) -> AssemblyState:
    """Sample a diverse, physically reachable assembly state for visual training/validation."""
    st = AssemblyState()
    if force_opening:
        return st

    # Decide cover 0 closed?
    c0_closed = bool(rng.random() < 0.40)
    c1_closed = bool(len(kit.cover1_bays) > 0 and rng.random() < 0.35)
    st.cover_closed = [c0_closed, c1_closed]

    for i in range(3):
        must_occ = (c0_closed and i in kit.cover0_bays) or (c1_closed and i in kit.cover1_bays)
        blocked = (i == 2 and kit.bay2_stacked_on_c0 and not c0_closed)
        if blocked:
            continue
        if must_occ or rng.random() < 0.78:
            mode = MODE_WITNESS if (rng.random() < 0.50) else MODE_FAST
            st.bay_mode[i] = mode
            u = rng.random()
            if (not must_occ) and u < 0.18:
                st.bay_status[i] = POPPED
            elif u < 0.56:
                st.bay_status[i] = JAMMED
            else:
                st.bay_status[i] = SEATED

    st.arm_station = int(rng.integers(-1, 3))
    return st


def build_visual_dataset(kits: list[KitSpec], n_frames: int, rng: np.random.Generator,
                         cam_modes: tuple[str, ...] = ("clean", "noisy_dim")) -> dict:
    """Generate uncropped 96x96x3 RGB frames + interaction-derived targets from `kits`."""
    imgs = np.empty((n_frames, 96, 96, 3), dtype=np.uint8)
    bay_lbl = np.empty((n_frames, 3), dtype=np.int64)
    cov_lbl = np.empty((n_frames, 2), dtype=np.float32)
    is_open = np.zeros(n_frames, dtype=np.float32)
    # Interaction-outcome binary targets (sampled empirically from actual seat rollouts, NOT exact scalars!)
    jam_outcome = np.zeros((n_frames, 3), dtype=np.float32)
    occ_lbl = np.zeros((n_frames, 2, 3), dtype=np.float32)
    notch_lbl = np.zeros((n_frames, 2, 3), dtype=np.float32)
    stack_lbl = np.zeros(n_frames, dtype=np.float32)

    for k in range(n_frames):
        kit = kits[int(rng.integers(len(kits)))]
        open_flag = (k % 4 == 0)  # 25% opening frames for sharp affordance/risk learning!
        st = _sample_random_state(kit, rng, force_opening=open_flag)
        raw = render_state_rgb(kit, st, size=96)
        cm = cam_modes[int(rng.integers(len(cam_modes)))]
        imgs[k] = corrupt_camera_rgb(raw, cm, rng)
        for i in range(3):
            bay_lbl[k, i] = true_visual_bay_label(kit, st, i)
            # Sample actual binary seat outcome (0 or 1) from socket physics — zero scalar leak!
            jam_outcome[k, i] = float(rng.random() < P_JAM_BY_SOCKET[kit.sockets[i]])
        cov_lbl[k, 0] = float(st.cover_closed[0])
        cov_lbl[k, 1] = float(st.cover_closed[1])
        is_open[k] = float(open_flag)
        for b in kit.cover0_bays:
            occ_lbl[k, 0, b] = 1.0
            if kit.cover0_has_notch:
                notch_lbl[k, 0, b] = 1.0
        for b in kit.cover1_bays:
            occ_lbl[k, 1, b] = 1.0
            if kit.cover1_has_notch:
                notch_lbl[k, 1, b] = 1.0
        stack_lbl[k] = float(kit.bay2_stacked_on_c0)

    return dict(
        imgs=imgs, bay_lbl=bay_lbl, cov_lbl=cov_lbl, is_open=is_open,
        jam_outcome=jam_outcome, occ_lbl=occ_lbl, notch_lbl=notch_lbl, stack_lbl=stack_lbl,
    )


def train_bench_vision(train_ds: dict, seed: int, device: torch.device,
                       epochs: int = 18, batch_size: int = 128) -> BenchVisionNet:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = BenchVisionNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    n = len(train_ds["imgs"])
    steps_per_ep = n // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-4)

    imgs_all = train_ds["imgs"]
    bay_all = train_ds["bay_lbl"]
    cov_all = train_ds["cov_lbl"]
    open_all = train_ds["is_open"]
    jam_all = train_ds["jam_outcome"]
    occ_all = train_ds["occ_lbl"]
    not_all = train_ds["notch_lbl"]
    stk_all = train_ds["stack_lbl"]

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s0 in range(0, n - batch_size + 1, batch_size):
            idx = perm[s0:s0 + batch_size]
            x = torch.from_numpy(imgs_all[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
            yb = torch.from_numpy(bay_all[idx]).to(device)
            yc = torch.from_numpy(cov_all[idx]).to(device)
            yo = torch.from_numpy(open_all[idx]).to(device)
            yj = torch.from_numpy(jam_all[idx]).to(device)
            yocc = torch.from_numpy(occ_all[idx]).to(device)
            ynot = torch.from_numpy(not_all[idx]).to(device)
            ystk = torch.from_numpy(stk_all[idx]).to(device)

            out = model(x)
            l_bay = F.cross_entropy(out["bay_vis"].reshape(-1, 5), yb.reshape(-1))
            l_cov = F.binary_cross_entropy_with_logits(out["cover"], yc)
            # Supervise opening-frame affordance & empirical jam-risk heads ONLY on opening frames!
            m = yo > 0.5
            if m.any():
                l_risk = F.binary_cross_entropy_with_logits(out["risk"][m], yj[m])
                l_occ = F.binary_cross_entropy_with_logits(out["occ"][m], yocc[m])
                l_not = F.binary_cross_entropy_with_logits(out["notch"][m], ynot[m])
                l_stk = F.binary_cross_entropy_with_logits(out["stacked"][m], ystk[m])
                loss = l_bay + 0.5 * l_cov + 0.8 * (l_risk + l_occ + l_not + l_stk)
            else:
                loss = l_bay + 0.5 * l_cov

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

    model.eval()
    return model


# Unlabelled training-kit RGB reference statistics (strictly from the 160 training kits' noisy_dim opening frames)
TRAIN_REF_MEAN = np.array([71.22, 76.10, 80.99], dtype=np.float32)
TRAIN_REF_STD = np.array([39.87, 34.92, 30.21], dtype=np.float32)


def self_cal_photometric_norm(rgb_u8: np.ndarray) -> np.ndarray:
    """Zero-label test-time photometric self-calibration: align channel mean & std to unlabelled
    training workbench reference statistics (ZERO OOD training, ZERO test labels!)."""
    x = rgb_u8.astype(np.float32)
    m = x.mean(axis=(0, 1))
    s = np.maximum(x.std(axis=(0, 1)), 8.0)
    y = (x - m) * (TRAIN_REF_STD / s) + TRAIN_REF_MEAN
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


@torch.no_grad()
def predict_frame_numpy(model: BenchVisionNet, rgb_u8: np.ndarray, device: torch.device,
                        use_self_cal: bool = False) -> dict:
    """Run `BenchVisionNet` on one `(96,96,3)` or batch `(N,96,96,3)` uint8 frame(s).
    When `use_self_cal=True`, applies zero-label photometric self-normalization + 5-shift
    (0, +-1 px) test-time ensembling with ZERO retraining or OOD labels."""
    single = (rgb_u8.ndim == 3)
    if use_self_cal and single:
        base = self_cal_photometric_norm(rgb_u8)
        shifts = [base] + [np.roll(np.roll(base, dy, axis=0), dx, axis=1)
                           for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))]
        arr = np.stack(shifts, axis=0)
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().to(device) / 255.0
        out = model(x)
        return dict(
            feat=out["feat"].mean(dim=0).cpu().numpy(),
            bay_probs=F.softmax(out["bay_vis"], dim=-1).mean(dim=0).cpu().numpy(),
            cover_probs=torch.sigmoid(out["cover"]).mean(dim=0).cpu().numpy(),
            risk_probs=torch.sigmoid(out["risk"]).mean(dim=0).cpu().numpy(),
            occ_probs=torch.sigmoid(out["occ"]).mean(dim=0).cpu().numpy(),
            notch_probs=torch.sigmoid(out["notch"]).mean(dim=0).cpu().numpy(),
            stacked_prob=float(torch.sigmoid(out["stacked"]).mean(dim=0).item()),
        )

    arr = rgb_u8[None] if single else rgb_u8
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().to(device) / 255.0
    out = model(x)
    res = dict(
        feat=out["feat"].cpu().numpy(),
        bay_probs=F.softmax(out["bay_vis"], dim=-1).cpu().numpy(),
        cover_probs=torch.sigmoid(out["cover"]).cpu().numpy(),
        risk_probs=torch.sigmoid(out["risk"]).cpu().numpy(),
        occ_probs=torch.sigmoid(out["occ"]).cpu().numpy(),
        notch_probs=torch.sigmoid(out["notch"]).cpu().numpy(),
        stacked_prob=torch.sigmoid(out["stacked"]).cpu().numpy(),
    )
    if single:
        return {k: v[0] for k, v in res.items()}
    return res


@torch.no_grad()
def infer_wm_spec_from_opening_rgb(model: BenchVisionNet, rgb0_u8: np.ndarray,
                                   vis_cal: VisualChannelCal, device: torch.device,
                                   use_self_cal: bool = False) -> WorldModelSpec:
    """Infer the kit's ENTIRE `WorldModelSpec` strictly from the single opening 96x96x3 RGB frame!"""
    pred = predict_frame_numpy(model, rgb0_u8, device, use_self_cal=use_self_cal)
    p_jam = tuple(float(np.clip(pred["risk_probs"][i], 0.02, 0.50)) for i in range(3))
    c0_bays = tuple(i for i in range(3) if pred["occ_probs"][0, i] >= 0.50)
    if not c0_bays:
        c0_bays = (int(np.argmax(pred["occ_probs"][0])),)
    c1_bays = tuple(i for i in range(3) if (pred["occ_probs"][1, i] >= 0.50 and i not in c0_bays))
    c0_notch = bool(any(pred["notch_probs"][0, i] >= 0.50 for i in c0_bays))
    c1_notch = bool(any(pred["notch_probs"][1, i] >= 0.50 for i in c1_bays))
    stacked = bool(pred["stacked_prob"] >= 0.50)
    return WorldModelSpec(
        p_jam=p_jam,
        cover0_bays=c0_bays,
        cover1_bays=c1_bays,
        cover0_has_notch=c0_notch,
        cover1_has_notch=c1_notch,
        bay2_stacked_on_c0=stacked,
        vis_cal=vis_cal,
    )


@torch.no_grad()
def infer_obs_flags_from_rgb(model: BenchVisionNet, rgb_u8: np.ndarray, device: torch.device,
                             use_self_cal: bool = False):
    """Extract per-bay `(jam_flags, popped_flags, cover_closed_pred)` strictly from one 96x96x3 RGB frame."""
    pred = predict_frame_numpy(model, rgb_u8, device, use_self_cal=use_self_cal)
    bp = pred["bay_probs"]  # (3, 5): EMPTY, SEATED, JAMMED, POPPED, OCCLUDED
    jam_flags = []
    pop_flags = []
    for i in range(3):
        p_j = float(bp[i, VIS_JAMMED] + bp[i, VIS_POPPED])
        p_s = float(bp[i, VIS_SEATED])
        # Flag JAM when defect probability exceeds seated probability (and bay is not predicted occluded/empty)
        jam_flags.append(bool(p_j > p_s and bp[i, VIS_OCCLUDED] < 0.55 and bp[i, VIS_EMPTY] < 0.55))
        pop_flags.append(bool(bp[i, VIS_POPPED] >= 0.40))
    cov_pred = [bool(pred["cover_probs"][0] >= 0.5), bool(pred["cover_probs"][1] >= 0.5)]
    return tuple(jam_flags), tuple(pop_flags), cov_pred, bp


@torch.no_grad()
def calibrate_vision_on_val(model: BenchVisionNet, val_kits: list[KitSpec],
                            device: torch.device, seed: int) -> tuple[VisualChannelCal, dict]:
    """Measure REAL empirical visual confusion rates & affordance accuracy strictly on the 40 val kits."""
    rng = np.random.default_rng(seed + 777)

    # 1. Opening-frame affordance & risk estimation accuracy on all 40 val kits x 4 noisy frames
    occ_ok, notch_ok, stack_ok, risk_errs, brass_preds, steel_preds = [], [], [], [], [], []
    for kit in val_kits:
        raw0 = render_state_rgb(kit, AssemblyState(), size=96)
        for _ in range(4):
            img = corrupt_camera_rgb(raw0, "noisy_dim", rng)
            p = predict_frame_numpy(model, img, device)
            for c, cbays, hn in ((0, kit.cover0_bays, kit.cover0_has_notch), (1, kit.cover1_bays, kit.cover1_has_notch)):
                for i in range(3):
                    occ_ok.append(float((p["occ_probs"][c, i] >= 0.5) == (i in cbays)))
                    notch_ok.append(float((p["notch_probs"][c, i] >= 0.5) == (hn and i in cbays)))
            stack_ok.append(float((p["stacked_prob"] >= 0.5) == kit.bay2_stacked_on_c0))
            for i in range(3):
                true_r = P_JAM_BY_SOCKET[kit.sockets[i]]
                risk_errs.append(abs(float(p["risk_probs"][i]) - true_r))
                if kit.sockets[i] == 1:
                    brass_preds.append(float(p["risk_probs"][i]))
                else:
                    steel_preds.append(float(p["risk_probs"][i]))

    # 2. Controlled per-mode visual defect detection confusion rates on noisy_dim RGB
    stats = {k: [0, 0] for k in ("fast_tp", "fast_fp", "wit_tp", "wit_fp", "notch_tp", "notch_fp", "pop_tp", "pop_fp")}
    for kit in val_kits:
        for _ in range(8):
            # Test each visible regime directly on rendered noisy_dim frames!
            for mode_name, mode_code, cov0 in (
                ("fast", MODE_FAST, False),
                ("wit", MODE_WITNESS, False),
                ("notch", MODE_WITNESS, True),
            ):
                if mode_name == "notch" and not kit.cover0_has_notch:
                    continue
                for true_st in (SEATED, JAMMED):
                    st = AssemblyState(
                        bay_status=[true_st, SEATED, EMPTY],
                        bay_mode=[mode_code, MODE_FAST, MODE_NONE],
                        cover_closed=[cov0, False],
                    )
                    img = corrupt_camera_rgb(render_state_rgb(kit, st, size=96), "noisy_dim", rng)
                    jf, _, _, _ = infer_obs_flags_from_rgb(model, img, device)
                    key = f"{mode_name}_{'tp' if true_st == JAMMED else 'fp'}"
                    stats[key][0] += int(jf[0])
                    stats[key][1] += 1

            # Popped vs Seated (after tug_test)
            for true_st in (SEATED, POPPED):
                st = AssemblyState(bay_status=[true_st, EMPTY, EMPTY], bay_mode=[MODE_FAST, MODE_NONE, MODE_NONE])
                img = corrupt_camera_rgb(render_state_rgb(kit, st, size=96), "noisy_dim", rng)
                _, pf, _, _ = infer_obs_flags_from_rgb(model, img, device)
                key = "pop_tp" if true_st == POPPED else "pop_fp"
                stats[key][0] += int(pf[0])
                stats[key][1] += 1

    def _rate(k, lo=0.005, hi=0.995):
        c, n = stats[k]
        return float(np.clip((c + 0.5) / (n + 1.0), lo, hi))

    vc = VisualChannelCal(
        tpr_live_torque=0.95,
        fpr_live_torque=0.02,
        tpr_fast=_rate("fast_tp", 0.30, 0.99),
        fpr_fast=_rate("fast_fp", 0.005, 0.40),
        tpr_witness=_rate("wit_tp", 0.50, 0.995),
        fpr_witness=_rate("wit_fp", 0.005, 0.30),
        tpr_notch=_rate("notch_tp", 0.50, 0.995),
        fpr_notch=_rate("notch_fp", 0.005, 0.30),
        tpr_popped=_rate("pop_tp", 0.80, 0.995),
        fpr_popped=_rate("pop_fp", 0.005, 0.20),
    )
    diag = dict(
        val_occ_acc=float(np.mean(occ_ok)),
        val_notch_acc=float(np.mean(notch_ok)),
        val_stacked_acc=float(np.mean(stack_ok)),
        val_risk_mae=float(np.mean(risk_errs)),
        val_brass_mean_pjam=float(np.mean(brass_preds)),
        val_steel_mean_pjam=float(np.mean(steel_preds)),
        vis_cal=vc.__dict__,
    )
    return vc, diag


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_kits = get_split_kits("train")
    val_kits = get_split_kits("val")
    print(f"=== Training 3-Seed Visual World Model BenchVisionNet on {device} ===", flush=True)
    print(f"  Train kits: {len(train_kits)} (IDs 10000..10159) | Val kits: {len(val_kits)} (IDs 20000..20039)", flush=True)

    # Generate 16,000 real 96x96x3 RGB training frames strictly from the 160 train kits!
    t_ds = time.time()
    train_ds = build_visual_dataset(train_kits, n_frames=16000, rng=np.random.default_rng(31000))
    print(f"  Rendered 16,000 96x96x3 training RGB frames in {time.time()-t_ds:.1f}s", flush=True)

    seeds = (3101, 3102, 3103)
    cal_summary = dict(seeds={}, ckpt_hashes={}, n_params=0, n_train_frames=16000, n_train_kits=len(train_kits), n_val_kits=len(val_kits))

    for s in seeds:
        ts = time.time()
        m = train_bench_vision(train_ds, seed=s, device=device, epochs=18, batch_size=128)
        cal_summary["n_params"] = sum(p.numel() for p in m.parameters())
        ckpt_p = MODELS_DIR / f"bench_vision_s{s}.pt"
        torch.save(m.state_dict(), ckpt_p)
        cal_summary["ckpt_hashes"][ckpt_p.name] = sha256_short(ckpt_p)

        vc, diag = calibrate_vision_on_val(m, val_kits, device, seed=s)
        cal_summary["seeds"][str(s)] = diag
        print(
            f"  [Seed {s}] {time.time()-ts:4.1f}s | occ={diag['val_occ_acc']*100:5.1f}% "
            f"notch={diag['val_notch_acc']*100:5.1f}% stack={diag['val_stacked_acc']*100:5.1f}% | "
            f"p_jam(brass/steel)={diag['val_brass_mean_pjam']:.3f}/{diag['val_steel_mean_pjam']:.3f} | "
            f"TPR(fast/wit/notch/pop)={vc.tpr_fast:.2f}/{vc.tpr_witness:.2f}/{vc.tpr_notch:.2f}/{vc.tpr_popped:.2f} "
            f"FPR={vc.fpr_fast:.2f}/{vc.fpr_witness:.2f}/{vc.fpr_notch:.2f}/{vc.fpr_popped:.3f}",
            flush=True,
        )

    cal_summary["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT / "vision_wm_calibration.json").write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")
    print(f"\nSaved vision calibration to {OUT / 'vision_wm_calibration.json'} in {cal_summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
