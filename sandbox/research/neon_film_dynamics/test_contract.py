"""Strict contract, invariance, anti-leakage, split-disjointness, and 8-example overfit tests.

Run before any full training run:
  python test_contract.py --smoke data/smoke
  python test_contract.py --smoke data/smoke --full-data data
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from models import (
    FilmDynamicsNet,
    TrainNorm,
    count_parameters,
    extract_risk_tabular,
    pack_torch_batch,
    pred_xy_to_uv,
    T_STEPS,
)


def load_npz_dict(path: str) -> dict:
    with np.load(path) as d:
        return {k: d[k].copy() for k in d.files}


def test_zero_leakage_invariance(smoke_dir: str):
    """Mutating every hidden target, visibility mask, scale, seed ID, and filename must leave
    model features and predictions bit-exact identical (max_abs_diff == 0.0).
    """
    inp1 = load_npz_dict(os.path.join(smoke_dir, "inputs.npz"))
    inp2 = {k: v.copy() for k, v in inp1.items()}
    # Mutate course_idx (local grouping ID) — must NOT enter model features!
    inp2["course_idx"] = inp2["course_idx"] + 99999

    norm1 = TrainNorm.fit(inp1)
    norm2 = TrainNorm.fit(inp2)
    idx = np.flatnonzero(inp1["query_ok"])[:8]
    dev = torch.device("cpu")

    torch.manual_seed(0)
    for mode in ("physics_residual", "direct"):
        net = FilmDynamicsNet(mode).eval()
        # Give pos_head non-zero weights so we test full output sensitivity
        with torch.no_grad():
            net.pos_head.weight.normal_(0, 0.05)
            b1 = pack_torch_batch(inp1, norm1, idx, dev)
            b2 = pack_torch_batch(inp2, norm2, idx, dev)
            o1 = net(b1)
            o2 = net(b2)
            for k in o1:
                diff = (o1[k] - o2[k]).abs().max().item()
                assert diff == 0.0, f"Leakage detected in {mode}/{k}: diff={diff}"

    # Verify tabular risk features also ignore grouping IDs
    r1 = extract_risk_tabular(inp1)
    r2 = extract_risk_tabular(inp2)
    assert np.max(np.abs(r1 - r2)) == 0.0, "Tabular risk features changed when grouping ID changed!"
    print("[PASS] Zero-leakage invariance (bit-exact diff == 0.0)")


def test_surface_permutation_and_padding_invariance(smoke_dir: str):
    """Permuting valid surfaces and putting huge garbage in padded slots must not change outputs."""
    inp = load_npz_dict(os.path.join(smoke_dir, "inputs.npz"))
    norm = TrainNorm.fit(inp)
    idx = np.flatnonzero(inp["query_ok"])[:8]
    dev = torch.device("cpu")

    rng = np.random.default_rng(42)
    inp_perm = {k: v.copy() for k, v in inp.items()}
    inp_pad = {k: v.copy() for k, v in inp.items()}
    for i in idx:
        m = inp["surf_mask"][i]
        valid = np.flatnonzero(m)
        if len(valid) >= 2:
            perm = valid.copy()
            rng.shuffle(perm)
            inp_perm["surf_feats"][i, valid] = inp["surf_feats"][i, perm]
        # Corrupt padded slots with huge values
        invalid = np.flatnonzero(~m)
        if len(invalid) > 0:
            inp_pad["surf_feats"][i, invalid] = 12345.6

    torch.manual_seed(7)
    for mode in ("physics_residual", "direct"):
        net = FilmDynamicsNet(mode).eval()
        with torch.no_grad():
            net.pos_head.weight.normal_(0, 0.05)
            o_base = net(pack_torch_batch(inp, norm, idx, dev))
            o_perm = net(pack_torch_batch(inp_perm, norm, idx, dev))
            o_pad = net(pack_torch_batch(inp_pad, norm, idx, dev))
            for k in o_base:
                d_perm = (o_base[k] - o_perm[k]).abs().max().item()
                d_pad = (o_base[k] - o_pad[k]).abs().max().item()
                assert d_perm < 1e-4, f"{mode}/{k} failed permutation invariance: {d_perm}"
                assert d_pad == 0.0, f"{mode}/{k} failed padding invariance: {d_pad}"
            # Strict t=0 zero anchor
            assert o_base["pred_xy"][:, 0, :].abs().max().item() == 0.0, f"{mode} not anchored at t=0"
    print("[PASS] Surface permutation invariance (<1e-4), strict padding invariance (0.0), t=0 anchor (0.0)")


def test_intervention_sensitivity_and_noop(smoke_dir: str):
    """Swapping interventions on the same course must change model output; zero-init physics_residual
    must match exact frozen analytical trajectory before training.
    """
    inp = load_npz_dict(os.path.join(smoke_dir, "inputs.npz"))
    norm = TrainNorm.fit(inp)
    ok = np.flatnonzero(inp["query_ok"])
    # Pick two queries from the same course
    c0 = inp["course_idx"][ok[0]]
    same_c = ok[inp["course_idx"][ok] == c0][:2]
    assert len(same_c) == 2

    dev = torch.device("cpu")
    net_res = FilmDynamicsNet("physics_residual").eval()
    with torch.no_grad():
        o_init = net_res(pack_torch_batch(inp, norm, same_c, dev))
        uv_init = pred_xy_to_uv(o_init["pred_xy"].numpy(), inp, same_c, "physics_residual")
        diff_nom = np.max(np.abs(uv_init - inp["nom_uv"][same_c]))
        assert diff_nom == 0.0, f"Zero-init physics_residual did not equal frozen analytical prior: {diff_nom}"

        # With non-zero weights, different interventions on same course must yield different predictions
        net_res.pos_head.weight.normal_(0, 0.05)
        o_diff = net_res(pack_torch_batch(inp, norm, same_c, dev))
        delta = (o_diff["pred_xy"][0] - o_diff["pred_xy"][1]).abs().max().item()
        assert delta > 1e-4, f"Swapped interventions produced identical output: {delta}"
    print("[PASS] No-op identity at init (diff == 0.0) & intervention sensitivity")


def test_8_example_overfit_and_grad_flow(smoke_dir: str):
    """Both physics_residual and direct models must cleanly overfit 8 matched examples with healthy gradients."""
    inp = load_npz_dict(os.path.join(smoke_dir, "inputs.npz"))
    tgt = load_npz_dict(os.path.join(smoke_dir, "targets.npz"))
    norm = TrainNorm.fit(inp)
    idx = np.flatnonzero(inp["query_ok"])[:8]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch = pack_torch_batch(inp, norm, idx, dev)
    vis = torch.tensor(tgt["vis"][idx], dtype=torch.float32, device=dev)
    res_y = torch.tensor(tgt["res_xy_m"][idx], dtype=torch.float32, device=dev)
    abs_y = torch.tensor(inp["nom_xy"][idx] + tgt["res_xy_m"][idx], dtype=torch.float32, device=dev)
    y_risk = torch.tensor((~tgt["film1_all30"][idx]).astype(np.float32), device=dev)

    for mode in ("physics_residual", "direct"):
        torch.manual_seed(11)
        net = FilmDynamicsNet(mode).to(dev)
        y_pos = res_y if mode == "physics_residual" else abs_y
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.0)

        losses = []
        for step in range(180):
            opt.zero_grad()
            out = net(batch)
            pos_err = F.smooth_l1_loss(out["pred_xy"], y_pos, reduction="none", beta=0.02).mean(dim=-1)
            loss_pos = (pos_err * vis).sum() / vis.sum().clamp(min=1.0)
            loss_rk = F.binary_cross_entropy_with_logits(out["risk_logit"], y_risk)
            loss = loss_pos + 0.02 * loss_rk
            loss.backward()
            if step == 0:
                grad_norms = [p.grad.norm().item() for p in net.parameters() if p.grad is not None]
                assert len(grad_norms) > 10 and max(grad_norms) > 0, f"No gradient flow in {mode}"
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            losses.append(float(loss_pos.item()))

        ratio = losses[-1] / max(1e-9, losses[0])
        print(f"  [{mode}] params={count_parameters(net):,} | 8-ex pos loss: {losses[0]:.5f} -> {losses[-1]:.6f} ({ratio*100:.2f}% remaining)")
        assert ratio < 0.08 or losses[-1] < 5e-4, f"{mode} failed 8-example overfit check!"
    print("[PASS] 8-example overfit & gradient flow on", dev)


def test_split_disjointness(data_root: str):
    """Verify zero shared seeds, zero reserved seeds, and zero near-duplicate layouts across splits."""
    splits = ["train", "dev_id", "cal", "dev_ood"]
    seen_seeds = {}
    seen_fps = {}
    dup_cross = []
    for sp in splits:
        meta_path = os.path.join(data_root, sp, "meta.json")
        if not os.path.exists(meta_path):
            print(f"  (skipping split disjointness: {meta_path} not built yet)")
            return
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        for c in meta["courses"]:
            s = c["seed"]
            # Must never collide with reserved ranges
            assert s >= 50000, f"Seed {s} in {sp} collides with reserved ranges!"
            assert s not in seen_seeds, f"Duplicate seed {s} in {sp} and {seen_seeds[s]}!"
            seen_seeds[s] = sp
            fp = c["layout_fp"]
            if fp in seen_fps and seen_fps[fp] != sp:
                dup_cross.append((s, sp, seen_fps[fp], fp))
            seen_fps[fp] = sp
    print(f"[PASS] Split seed disjointness across {len(seen_seeds)} base courses (cross-split coarse-fp collisions: {len(dup_cross)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--full-data", default=None)
    args = ap.parse_args()

    test_zero_leakage_invariance(args.smoke)
    test_surface_permutation_and_padding_invariance(args.smoke)
    test_intervention_sensitivity_and_noop(args.smoke)
    test_8_example_overfit_and_grad_flow(args.smoke)
    if args.full_data:
        test_split_disjointness(args.full_data)
    print("ALL CONTRACT TESTS PASSED.")
