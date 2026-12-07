"""Run the dev-only dream-contamination baseline assay and write raw per-episode records."""
import argparse, json, hashlib, platform, subprocess, sys, time
from pathlib import Path
import torch
from afterimage.contamination import assay, summarize
from afterimage.training import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--worlds", type=int, default=60)
ap.add_argument("--probe-worlds", type=int, default=60)
ap.add_argument("--blind", type=int, default=12)
ap.add_argument("--probe-mode", default="mixed", choices=["mixed", "removed"])
ap.add_argument("--dev-base", type=int, default=None)
ap.add_argument("--persistence", type=float, default=0.0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=False)  # never overwrite a run
model, snap = checkpoint(a.checkpoint, "cpu")
t = time.time()
rows, base, weights = assay(model, n_probe=a.probe_worlds, n_worlds=a.worlds, blind=a.blind,
                   shape=tuple(snap["config"]["model"]["shape"]), persistence=a.persistence, probe_mode=a.probe_mode, dev_base=a.dev_base)
summary = summarize(rows)
manifest = {
    "command": " ".join(sys.argv), "checkpoint_sha256": hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "torch": torch.__version__, "python": platform.python_version(), "device": "cpu",
    "persistence": a.persistence, "probe_mode": a.probe_mode, "dev_base": a.dev_base, "blind_steps": a.blind, "probe_base_rate": base, "ledger_weights": weights,
    "seconds": time.time() - t, "split": "development only; no locked cohort used",
}
(out / "rows.json").write_text(json.dumps(rows))
(out / "summary.json").write_text(json.dumps({"manifest": manifest, "summary": summary}, indent=1))
print(json.dumps({k: {m: v[m] for m in ("natural_false_dream_rate", "wrong_state_rate", "DCE_vs_removal_brier", "DCE_vs_donor_swap_brier", "placebo_max_abs_diff")} for k, v in summary.items()}, indent=1))
print(manifest)
