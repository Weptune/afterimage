"""Run a development or locked recontact assay and write raw per-world records."""
import argparse, json, platform, subprocess, sys, time
from pathlib import Path
import torch
from afterimage.contamination import assay, summarize
from afterimage.training import checkpoint
from scripts.study_lock import digest, load_lock, validate_run

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--worlds", type=int, default=60)
ap.add_argument("--probe-worlds", type=int, default=60)
ap.add_argument("--blind", type=int, default=12)
ap.add_argument("--probe-mode", default="mixed", choices=["mixed", "removed"])
ap.add_argument("--dev-base", type=int, default=None)
ap.add_argument("--persistence", type=float, default=0.0)
ap.add_argument("--lock-sha256")
ap.add_argument("--manifest", default="docs/final_freeze_manifest.json")
a = ap.parse_args()
checkpoint_hash = digest(Path(a.checkpoint).read_bytes())
identity = dict(checkpoint_sha256=checkpoint_hash, worlds=a.worlds, probe_worlds=a.probe_worlds,
                blind_steps=a.blind, dev_base=a.dev_base, persistence=a.persistence, probe_mode=a.probe_mode)
if a.lock_sha256:
    lock = load_lock(a.manifest, a.lock_sha256)
    cohort = next((k for k, g in lock["cohorts"].items() if g["seed_start"] == a.dev_base), None)
    model_seed = next((s for s in lock["training_seeds"] if lock["checkpoint_sha256"][f"seed-{s}"] == checkpoint_hash), None)
    if cohort is None or model_seed is None or a.persistence not in lock["persistence_arms"]:
        ap.error("Unknown cohort, checkpoint or persistence arm")
    validate_run(lock, cohort, model_seed, a.persistence, identity)
elif a.dev_base is not None and any(a.dev_base < start + 400 and a.dev_base + a.worlds > start
                                    for start in (2_000_000, 3_000_000)):
    ap.error("Reserved cohort requires --lock-sha256")
out = Path(a.out); out.mkdir(parents=True, exist_ok=False)  # never overwrite a run
model, snap = checkpoint(a.checkpoint, "cpu")
t = time.time()
rows, base, weights = assay(model, n_probe=a.probe_worlds, n_worlds=a.worlds, blind=a.blind,
                   shape=tuple(snap["config"]["model"]["shape"]), persistence=a.persistence, probe_mode=a.probe_mode, dev_base=a.dev_base)
summary = summarize(rows)
manifest = {
    "command": " ".join(sys.argv),
    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "torch": torch.__version__, "python": platform.python_version(), "device": "cpu",
    "persistence": a.persistence, "probe_mode": a.probe_mode, "dev_base": a.dev_base, "blind_steps": a.blind, "probe_base_rate": base, "ledger_weights": weights,
    "seconds": time.time() - t, "split": "locked" if a.lock_sha256 else "development",
    **identity, "lock_sha256": a.lock_sha256,
}
row_bytes = json.dumps(rows).encode("utf-8")
(out / "rows.json").write_bytes(row_bytes)
manifest["rows_sha256"] = digest(row_bytes)
(out / "summary.json").write_text(json.dumps({"manifest": manifest, "summary": summary}, indent=1))
print(json.dumps({k: {m: v[m] for m in ("natural_false_dream_rate", "wrong_state_rate", "DCE_vs_removal_brier", "DCE_vs_donor_swap_brier", "placebo_max_abs_diff")} for k, v in summary.items()}, indent=1))
print(manifest)
