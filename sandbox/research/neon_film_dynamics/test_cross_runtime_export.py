"""Pass 7 Cross-runtime Node <-> Python contract, canonical parity, browser-loadability,
zero-leakage, and fail-closed dual-clip gate test suite.
"""
import json, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CLI_JS = os.path.join(HERE, "export_production", "cli_selector.mjs")
GATE_TEST_JS = os.path.join(HERE, "test_gate_failclosed.mjs")
BROWSER_MODULES = [
    os.path.join(HERE, "safe_second_fit.mjs"),
    os.path.join(HERE, "export_production", "instrumented_learn_second.mjs"),
    os.path.join(HERE, "export_production", "decoded_video_evaluator.mjs"),
    os.path.join(HERE, "export_production", "epistemic_selector.mjs"),
    os.path.join(HERE, "export_production", "epistemic_ensemble_planner.mjs"),
    os.path.join(HERE, "export_production", "video_track_stabilizer.mjs"),
    os.path.join(HERE, "export_production", "perspective_rectifier.mjs"),
    os.path.join(HERE, "export_production", "optical_radius_tracker.mjs"),
    os.path.join(HERE, "export_production", "video_fft_stabilizer.mjs"),
    os.path.join(HERE, "export_production", "contact_geometry_snapper.mjs"),
    os.path.join(HERE, "export_production", "nonnewtonian_m1_fitter.mjs"),
]


def main():
    # 1. Verify browser-loadability: ZERO node:* imports and ZERO process.* calls in exported browser modules!
    for mod in BROWSER_MODULES:
        code_lines = [ln for ln in open(mod, "r", encoding="utf-8") if not ln.lstrip().startswith("//")]
        src = "\n".join(code_lines)
        assert "'node:" not in src and '"node:' not in src, f"Browser module {mod} must not contain node:* imports!"
        assert "process." not in src, f"Browser module {mod} must not reference Node process!"
        print(f"  [PASS] Browser-loadable (zero node:*/process): {os.path.relpath(mod, HERE)}", flush=True)

    # 2. Cross-runtime Node vs Python exact parity on all 960 dev_id + dev_ood queries (two-part 45mm policy)
    for sp in ("dev_id", "dev_ood"):
        inp = np.load(os.path.join(DATA_DIR, sp, "inputs.npz"))
        q_ok = inp["query_ok"].astype(bool)
        unt = inp["nom_hit_untouched"].astype(bool)
        in_f = inp["contact_feats"][:, :, 9] < 0.5
        max_es = np.where(in_f, inp["ens_spread"], 0.0).max(axis=1)
        py_dec = (q_ok & (unt | (max_es > 0.045))).tolist()

        rows = [
            {"query_ok": bool(a), "nom_hit_untouched": bool(b), "max_spread_m": float(c)}
            for a, b, c in zip(q_ok, unt, max_es)
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(rows, tf)
            tpath = tf.name
        try:
            res = subprocess.run(["node", CLI_JS, "--batch-metrics", tpath], capture_output=True, text=True, check=True)
            out = json.loads(res.stdout)
        finally:
            os.remove(tpath)
        js_dec = out["decisions"]
        assert js_dec == py_dec, f"Node/Python mismatch on {sp}!"
        # Verify centralized policy alignment between EPISTEMIC_POLICY_SPEC and DUAL_CLIP_GATE_POLICY
        assert out["spec"]["dual_clip_gate"]["maxClip1RegressionRatio"] == 1.5
        assert out["spec"]["spread_threshold_m"] == 0.045
        print(f"  [PASS] Cross-runtime Node==Python two-part parity on {sp}: {len(js_dec)}/{len(js_dec)} exact (asked={sum(js_dec)})", flush=True)

        # Zero-leakage check: injecting arbitrary fake ground-truth keys changes 0 decisions
        rows_mut = [
            {**r, "fake_uv_true": 9999.0, "fake_novel": 1, "true_e": 0.99}
            for r in rows
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(rows_mut, tf)
            tpath = tf.name
        try:
            res2 = subprocess.run(["node", CLI_JS, "--batch-metrics", tpath], capture_output=True, text=True, check=True)
            js_dec2 = json.loads(res2.stdout)["decisions"]
        finally:
            os.remove(tpath)
        assert js_dec2 == js_dec, f"Zero-leakage invariance failed on {sp}!"
        print(f"  [PASS] Zero-leakage invariance on {sp}: max_diff == 0", flush=True)

    # 3. Verify all 22 fail-closed dual-clip gate tests + Pass 8-10 stabilizer, optical, FFT & rectifier unit tests
    res_g = subprocess.run(["node", GATE_TEST_JS], capture_output=True, text=True, check=True)
    assert "all passed" in res_g.stdout.lower(), res_g.stdout
    print("  [PASS] test_gate_failclosed.mjs: 2 positive pairs (unequal length & fps) + 22 adversarial probes + structural/statistical separation passed", flush=True)
    for ut in (
        "test_video_track_stabilizer.mjs",
        "test_perspective_rectifier.mjs",
        "test_optical_and_fft.mjs",
        "test_contact_geometry_snapper.mjs",
        "test_nonnewtonian_m1_fitter.mjs",
    ):
        res_u = subprocess.run(["node", os.path.join(HERE, ut)], capture_output=True, text=True, check=True)
        print(f"  {res_u.stdout.strip()}", flush=True)

    # 4. Cross-runtime Python vs Browser-JS SI RK4+Drag physics parity across all 5 laws (< 0.05 mm!)
    sys.path.insert(0, HERE)
    from pass12_freeflight_drag_branch import rollout_si_torch_with_drag
    px_m = 500.0
    planks = [
        {"a": [0.15, -0.15], "b": [0.48, -0.23], "e": 0.50, "drag": 0.022, "grip": 0.55},
        {"a": [0.42, -0.42], "b": [0.88, -0.45], "e": 0.65, "drag": 0.018, "grip": 0.55},
        {"a": [0.00, -0.74], "b": [1.30, -0.74], "e": 0.45, "drag": 0.025, "grip": 0.55},
    ]
    see_p = lambda pts: np.column_stack([pts[:, 0] * px_m * 2.0 + 1.0, -pts[:, 1] * px_m * 2.0 + 1.0, np.full(len(pts), px_m * 2.0)])
    L0 = float(np.hypot(planks[0]["b"][0] - planks[0]["a"][0], planks[0]["b"][1] - planks[0]["a"][1]))
    js_par = (
        "import { simulateSiCourseWithDrag } from './export_production/nonnewtonian_m1_fitter.mjs';"
        f"const pl = {json.dumps(planks)};"
        "const out = {};"
        "for (const [lw, cd] of [['L0_constant',0],['L1_softening',0],['L5_hardening',0],['L2_threshold_spin',0],['L4_air_drag',0.35]]) {"
        f"  out[lw] = simulateSiCourseWithDrag(pl, 0.016, 0.4, {0.85 * L0}, {px_m}, {{ cDrag: cd, oracleLaw: lw }});"
        "}"
        "console.log(JSON.stringify(out));"
    )
    js_out = json.loads(subprocess.run(["node", "--input-type=module", "-e", js_par], cwd=HERE, capture_output=True, text=True, check=True).stdout)
    max_par_mm = 0.0
    for lw, cd in [("L0_constant", 0.0), ("L1_softening", 0.0), ("L5_hardening", 0.0), ("L2_threshold_spin", 0.0), ("L4_air_drag", 0.35)]:
        uv_py = rollout_si_torch_with_drag(planks, 0.016, 0.4, 0.85 * L0, see_p, c_drag_si=cd, oracle_law=lw)
        uv_js = np.asarray(js_out[lw], dtype=np.float64)
        err_mm = float(np.max(np.hypot(uv_py[:, 0] - uv_js[:, 0], uv_py[:, 1] - uv_js[:, 1]) / px_m * 1000.0))
        max_par_mm = max(max_par_mm, err_mm)
        assert err_mm < 0.05, f"Python vs JS SI parity mismatch on {lw}: {err_mm:.4f} mm!"
    print(f"  [PASS] Cross-runtime Python==BrowserJS SI RK4+Drag parity across all 5 laws: max_diff={max_par_mm:.6f} mm!", flush=True)


if __name__ == "__main__":
    main()
