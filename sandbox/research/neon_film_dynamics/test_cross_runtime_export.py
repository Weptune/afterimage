"""Cross-runtime Node <-> Python contract, parity, and zero-leakage test for the
evidence-backed production export (`export_production/selector_and_gate.mjs`).
"""
import json, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
EXPORT_JS = os.path.join(HERE, "export_production", "selector_and_gate.mjs")
SAFE_JS = os.path.join(HERE, "safe_second_fit.mjs")


def main():
    # 1. Cross-runtime Node vs Python exact parity on all 960 dev_id + dev_ood queries
    for sp in ("dev_id", "dev_ood"):
        inp = np.load(os.path.join(DATA_DIR, sp, "inputs.npz"))
        q_ok = inp["query_ok"].astype(bool)
        unt = inp["nom_hit_untouched"].astype(bool)
        py_dec = (q_ok & unt).tolist()

        rows = [{"query_ok": bool(a), "nom_hit_untouched": bool(b)} for a, b in zip(q_ok, unt)]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(rows, tf)
            tpath = tf.name
        try:
            res = subprocess.run(["node", EXPORT_JS, "--batch-flags", tpath], capture_output=True, text=True, check=True)
            out = json.loads(res.stdout)
        finally:
            os.remove(tpath)
        js_dec = out["decisions"]
        assert js_dec == py_dec, f"Node/Python mismatch on {sp}!"
        print(f"  [PASS] Cross-runtime Node==Python parity on {sp}: {len(js_dec)}/{len(js_dec)} exact matches (asked={sum(js_dec)})", flush=True)

        # Zero-leakage check: adding arbitrary fake ground-truth keys changes 0 decisions
        rows_mut = [{"query_ok": bool(a), "nom_hit_untouched": bool(b), "fake_uv_true": 9999.0, "fake_novel": 1} for a, b in zip(q_ok, unt)]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(rows_mut, tf)
            tpath = tf.name
        try:
            res2 = subprocess.run(["node", EXPORT_JS, "--batch-flags", tpath], capture_output=True, text=True, check=True)
            js_dec2 = json.loads(res2.stdout)["decisions"]
        finally:
            os.remove(tpath)
        assert js_dec2 == js_dec, f"Zero-leakage invariance failed on {sp}!"
        print(f"  [PASS] Zero-leakage invariance on {sp}: max_diff == 0", flush=True)

    # 2. Verify all 5 adversarial tests of safe_second_fit.mjs pass
    res_g = subprocess.run(["node", SAFE_JS, "--self-test"], capture_output=True, text=True, check=True)
    assert "all 5 adversarial tests passed" in res_g.stdout.lower(), res_g.stdout
    print("  [PASS] safe_second_fit.mjs dual-clip replay gate: 5/5 adversarial tests passed", flush=True)


if __name__ == "__main__":
    main()
