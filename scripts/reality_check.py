"""Run the development-only one-glance reality-check comparison."""
import argparse, json, hashlib, subprocess, sys, time
from pathlib import Path
import torch
from afterimage.reality_check import evaluate
from afterimage.training import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--worlds", type=int, default=100)
ap.add_argument("--dream", default="own", choices=["own", "swap"])
ap.add_argument("--dev-base", type=int, default=1_100_000)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
model, snap = checkpoint(a.checkpoint, "cpu")
t = time.time()
rows, weights = evaluate(model, n_worlds=a.worlds, dev_base=a.dev_base, dream=a.dream,
                         shape=tuple(snap["config"]["model"]["shape"]))
(out / "rows.json").write_text(json.dumps(rows))
(out / "manifest.json").write_text(json.dumps({
    "command": " ".join(sys.argv), "checkpoint_sha256": hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "torch": torch.__version__, "device": "cpu", "ledger_weights": weights, "dream": a.dream,
    "seconds": time.time() - t, "split": "development only"}, indent=1))
print("done", len(rows))
