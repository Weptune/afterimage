"""Pass 3A Follow-up: Diagnose & Test a Repaired Direct Architecture (`DirectFourierGRU`).

Motivation:
  Paired replay (pass3a_paired_replay.json) showed that while legacy epoch-10->11 label
  mismatch prematurely froze `FilmDynamicsNet("direct")` at epochs 8-10 (pk ~199 mm),
  even training the original non-autoregressive 6-dim time-basis `direct` net to epoch 55
  only reaches ~2% all30 on TRAIN (pk ~82 mm) and 0/8 on an 8-example overfit check.

Here we test a clean, physically-grounded repaired direct architecture (~1.2M params) that:
  1. Uses NO analytical counterfactual rollout (`nom_xy`, `nom_vxy`, `contact_feats`, `ens_spread`),
  2. Conditions on observable scene surfaces + intervention + Demo 1 sequence via Set-Transformer,
  3. Decodes trajectory velocity v(t) using multi-scale Fourier time embeddings (K=8 octaves)
     fed through a 2-layer bidirectional GRU (no cusp-smearing smoothness penalty, zero decoder dropout),
  4. Integrates xy(t) = cumsum(v(t) * dt) from exact t=0 start (0.00 mm t=0 error!).

Step 1: Verify 8/8 all30 on the 8-example overfit sanity test.
Step 2: Train 3 seeds (11, 22, 33) on train (200 fit / 40 internal val) with fixed trajectory-only
        checkpoint selection, evaluate on train, dev_id, and dev_ood.
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import COURSE_SCALAR_DIM, DEMO_FEAT_DIM, INTERV_DIM, SURF_FEAT_DIM, T_HZ, T_STEPS
from models import TrainNorm, count_parameters, pack_torch_batch, pred_xy_to_uv
from train_and_eval import compute_trajectory_metrics, load_split

OUT_DIR = os.path.join(HERE, "outputs_v2")


class DirectFourierGRU(nn.Module):
    """Repaired direct trajectory world model: zero analytical rollout inputs,
    multi-scale Fourier time basis + BiGRU velocity decoder + exact t=0 integration.
    """
    def __init__(self, d_model: int = 160, n_heads: int = 4, n_layers: int = 2, n_octaves: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_octaves = n_octaves
        self.surf_enc = nn.Sequential(nn.Linear(SURF_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.demo_enc = nn.Sequential(nn.Linear(DEMO_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.demo_gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.ctx_enc = nn.Sequential(nn.Linear(COURSE_SCALAR_DIM + INTERV_DIM, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.scene_tf = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Multi-scale Fourier time basis: t, t^2, sin/cos(2^k * pi * t/4) for k=0..n_octaves-1
        t_grid = torch.linspace(0.0, 1.0, T_STEPS)
        feats = [t_grid, t_grid ** 2]
        for k in range(n_octaves):
            w = (2.0 ** k) * math.pi
            feats.append(torch.sin(w * t_grid))
            feats.append(torch.cos(w * t_grid))
        self.register_buffer("t_basis", torch.stack(feats, dim=-1))  # [T, 2 + 2*K]
        t_dim = 2 + 2 * n_octaves

        self.step_in = nn.Sequential(
            nn.Linear(t_dim + d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.dec_gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, bidirectional=True)
        self.vel_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )
        # Also allow a small gated direct refinement (zero at t=0) for ultra-sharp cusp alignment
        self.pos_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, batch: dict):
        B = batch["course_scalars"].shape[0]
        surf_h = self.surf_enc(batch["surf_feats"])
        demo_seq, _ = self.demo_gru(self.demo_enc(batch["demo1_seq"]))
        demo_tok = demo_seq.mean(dim=1, keepdim=True)
        ctx_tok = self.ctx_enc(torch.cat([batch["course_scalars"], batch["interv"]], dim=-1)).unsqueeze(1)

        tokens = torch.cat([ctx_tok, demo_tok, surf_h], dim=1)
        pad_mask = torch.cat([
            torch.zeros((B, 2), dtype=torch.bool, device=tokens.device),
            ~batch["surf_mask"],
        ], dim=1)
        tokens = self.scene_tf(tokens, src_key_padding_mask=pad_mask)

        valid_w = (~pad_mask).float().unsqueeze(-1)
        mean_tok = (tokens * valid_w).sum(dim=1) / valid_w.sum(dim=1).clamp(min=1.0)
        scene_vec = torch.cat([tokens[:, 0], mean_tok], dim=-1)  # [B, 2*d_model]

        t_exp = self.t_basis.unsqueeze(0).expand(B, -1, -1)
        s_exp = scene_vec.unsqueeze(1).expand(-1, T_STEPS, -1)
        h_in = self.step_in(torch.cat([t_exp, s_exp], dim=-1))
        h_dec, _ = self.dec_gru(h_in)

        vel = self.vel_head(h_dec)  # [B, T, 2] m/s
        dt = 1.0 / T_HZ
        # Exact integration with xy[:, 0] == 0.0!
        disp = torch.cumsum(vel[:, :-1] * dt, dim=1)
        xy_int = torch.cat([torch.zeros((B, 1, 2), dtype=vel.dtype, device=vel.device), disp], dim=1)
        # Small refinement also anchored to 0 at t=0
        ref = self.pos_head(h_dec)
        ref = ref - ref[:, 0:1]
        pred_xy = xy_int + 0.1 * ref
        return {"pred_xy": pred_xy}


@torch.no_grad()
def eval_model(net, inp, tgt, norm, device):
    net.eval()
    N = len(inp["query_ok"])
    uv = np.zeros((N, T_STEPS, 2), dtype=np.float32)
    idx_all = np.flatnonzero(inp["query_ok"])
    for s in range(0, len(idx_all), 64):
        bi = idx_all[s:s + 64]
        batch = pack_torch_batch(inp, norm, bi, device)
        pred_xy = net(batch)["pred_xy"].cpu().numpy()
        uv[bi] = pred_xy_to_uv(pred_xy, inp, bi, "direct")
    m, _ = compute_trajectory_metrics(uv, inp, tgt)
    err0 = np.hypot(uv[idx_all, 0, 0] - tgt["uv_true"][idx_all, 0, 0], uv[idx_all, 0, 1] - tgt["uv_true"][idx_all, 0, 1]) / tgt["scale"][idx_all] * 1000.0
    m["t0_max_mm"] = round(float(err0.max()), 3)
    return m, uv


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = os.path.join(HERE, "data")
    inp_tr, tgt_tr, _ = load_split(os.path.join(data_dir, "train"))
    inp_id, tgt_id, _ = load_split(os.path.join(data_dir, "dev_id"))
    inp_od, tgt_od, _ = load_split(os.path.join(data_dir, "dev_ood"))

    # Identical 200/40 split as train_and_eval.py
    tr_ok = np.flatnonzero(inp_tr["query_ok"] & (inp_tr["course_idx"] < 200))
    va_ok = np.flatnonzero(inp_tr["query_ok"] & (inp_tr["course_idx"] >= 200))
    norm = TrainNorm.fit(inp_tr)

    # Step 1: 8-example overfit sanity test!
    torch.manual_seed(7)
    net_ov = DirectFourierGRU().to(device)
    n_params = count_parameters(net_ov)
    print(f"DirectFourierGRU params: {n_params:,} | device={device}", flush=True)
    opt = torch.optim.AdamW(net_ov.parameters(), lr=2e-3, weight_decay=0.0)
    idx8 = tr_ok[:8]
    b8 = pack_torch_batch(inp_tr, norm, idx8, device)
    vis8 = torch.tensor(tgt_tr["vis"][idx8], dtype=torch.float32, device=device)
    y8 = torch.tensor(inp_tr["nom_xy"][idx8] + tgt_tr["res_xy_m"][idx8], dtype=torch.float32, device=device)
    for _ in range(400):
        opt.zero_grad()
        pred = net_ov(b8)["pred_xy"]
        dist = torch.sqrt(((pred - y8) ** 2).sum(dim=-1) + 1e-8) * vis8
        loss = dist.sum() / vis8.sum() + 0.5 * torch.topk(dist, k=16, dim=-1).values.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net_ov.parameters(), 2.0)
        opt.step()
    with torch.no_grad():
        pred8 = net_ov(b8)["pred_xy"].cpu().numpy()
        uv8 = pred_xy_to_uv(pred8, inp_tr, idx8, "direct")
        peaks8 = []
        for i, gi in enumerate(idx8):
            v = tgt_tr["vis"][gi]
            e = np.hypot(uv8[i, v, 0] - tgt_tr["uv_true"][gi, v, 0], uv8[i, v, 1] - tgt_tr["uv_true"][gi, v, 1]) / tgt_tr["scale"][gi] * 1000.0
            peaks8.append(float(e.max()))
    ov_pass = sum(p <= 30.0 for p in peaks8)
    print(f"  [8-example overfit check] passed={ov_pass}/8 | peak_med={np.median(peaks8):.2f} mm | max={max(peaks8):.2f} mm", flush=True)

    # Step 2: Full 3-seed training on 200-course fit split (120 epochs, fixed trajectory-only checkpoint selection!)
    seed_results = []
    uv_id_seeds = []
    uv_od_seeds = []
    for seed in (11, 22, 33):
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        net = DirectFourierGRU().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        epochs = 120
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        best_val = float("inf")
        best_ep = 0
        best_state = None
        rng = np.random.default_rng(seed + 777)

        for ep in range(1, epochs + 1):
            net.train()
            perm = rng.permutation(tr_ok)
            for s in range(0, len(perm), 48):
                bi = perm[s:s + 48]
                batch = pack_torch_batch(inp_tr, norm, bi, device)
                vis = torch.tensor(tgt_tr["vis"][bi], dtype=torch.float32, device=device)
                y_abs = torch.tensor(inp_tr["nom_xy"][bi] + tgt_tr["res_xy_m"][bi], dtype=torch.float32, device=device)
                opt.zero_grad()
                pred = net(batch)["pred_xy"]
                elem = F.smooth_l1_loss(pred, y_abs, reduction="none", beta=0.015).mean(dim=-1)
                loss_traj = (elem * vis).sum() / vis.sum().clamp(min=1.0)
                dist = torch.sqrt(((pred - y_abs) ** 2).sum(dim=-1) + 1e-8) * vis
                loss_peak = F.smooth_l1_loss(torch.topk(dist, k=16, dim=-1).values, torch.zeros((len(bi), 16), device=device), beta=0.015)
                # Velocity loss helps sharpen bounce transitions
                v_pred = (pred[:, 1:] - pred[:, :-1]) * T_HZ
                v_true = (y_abs[:, 1:] - y_abs[:, :-1]) * T_HZ
                v_vis = vis[:, 1:] * vis[:, :-1]
                loss_vel = (F.smooth_l1_loss(v_pred, v_true, reduction="none", beta=0.1).mean(dim=-1) * v_vis).sum() / v_vis.sum().clamp(min=1.0)
                loss = loss_traj + 0.5 * loss_peak + 0.05 * loss_vel
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

            net.eval()
            with torch.no_grad():
                v_sum, v_n = 0.0, 0
                for s in range(0, len(va_ok), 64):
                    bi = va_ok[s:s + 64]
                    batch = pack_torch_batch(inp_tr, norm, bi, device)
                    vis = torch.tensor(tgt_tr["vis"][bi], dtype=torch.float32, device=device)
                    y_abs = torch.tensor(inp_tr["nom_xy"][bi] + tgt_tr["res_xy_m"][bi], dtype=torch.float32, device=device)
                    pred = net(batch)["pred_xy"]
                    dist = torch.sqrt(((pred - y_abs) ** 2).sum(dim=-1) + 1e-8) * vis
                    v_sum += float(dist.max(dim=-1).values.sum())
                    v_n += len(bi)
                v_metric = v_sum / max(1, v_n)
            if v_metric < best_val:
                best_val = v_metric
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.to(device)
        m_tr, _ = eval_model(net, inp_tr, tgt_tr, norm, device)
        m_id, uv_id = eval_model(net, inp_id, tgt_id, norm, device)
        m_od, uv_od = eval_model(net, inp_od, tgt_od, norm, device)
        uv_id_seeds.append(uv_id)
        uv_od_seeds.append(uv_od)
        row = {
            "seed": seed, "best_ep": best_ep, "wall_s": round(time.perf_counter() - t0, 1),
            "train_all_all30": round(m_tr["all30_rate"], 4), "train_peak_med_mm": round(m_tr["peak_med_mm"], 2),
            "dev_id_all30": round(m_id["all30_rate"], 4), "dev_id_peak_med_mm": round(m_id["peak_med_mm"], 2), "dev_id_t0_max_mm": m_id["t0_max_mm"],
            "dev_ood_all30": round(m_od["all30_rate"], 4), "dev_ood_peak_med_mm": round(m_od["peak_med_mm"], 2), "dev_ood_t0_max_mm": m_od["t0_max_mm"],
        }
        seed_results.append(row)
        print(
            f"  [DirectFourierGRU s={seed} ep={best_ep:3d} {row['wall_s']:4.1f}s] "
            f"train={row['train_all_all30']*100:5.1f}% (pk {row['train_peak_med_mm']:5.1f}mm) | "
            f"dev_id={row['dev_id_all30']*100:5.1f}% (pk {row['dev_id_peak_med_mm']:5.1f}mm) | "
            f"dev_ood={row['dev_ood_all30']*100:5.1f}% (pk {row['dev_ood_peak_med_mm']:5.1f}mm)",
            flush=True,
        )

    ens_id, _ = compute_trajectory_metrics(np.mean(uv_id_seeds, axis=0), inp_id, tgt_id)
    ens_od, _ = compute_trajectory_metrics(np.mean(uv_od_seeds, axis=0), inp_od, tgt_od)
    out = {
        "model": "DirectFourierGRU",
        "params": n_params,
        "overfit_8_check": {"passed": ov_pass, "total": 8, "peak_med_mm": round(float(np.median(peaks8)), 2), "peak_max_mm": round(float(max(peaks8)), 2)},
        "seeds": seed_results,
        "ensemble_dev_id": {"all30": round(ens_id["all30_rate"], 4), "peak_med_mm": round(ens_id["peak_med_mm"], 2)},
        "ensemble_dev_ood": {"all30": round(ens_od["all30_rate"], 4), "peak_med_mm": round(ens_od["peak_med_mm"], 2)},
    }
    out_path = os.path.join(OUT_DIR, "pass3a_direct_repaired.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nEnsemble DirectFourierGRU: dev_id={ens_id['all30_rate']*100:.1f}% (pk {ens_id['peak_med_mm']:.1f}mm) | dev_ood={ens_od['all30_rate']*100:.1f}% (pk {ens_od['peak_med_mm']:.1f}mm)", flush=True)


if __name__ == "__main__":
    main()
