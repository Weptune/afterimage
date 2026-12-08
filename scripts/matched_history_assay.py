"""Run the matched-history blind-state intervention assay on development worlds."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from afterimage.matched_history import run_matched_assay, summarize_matched_history
from afterimage.training import checkpoint
from scripts.study_lock import digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", type=int, default=100)
    ap.add_argument("--probe-worlds", type=int, default=150)
    ap.add_argument("--calib-worlds", type=int, default=100)
    ap.add_argument("--blind", type=int, default=12)
    ap.add_argument("--dev-base", type=int, default=1_800_000)
    ap.add_argument("--persistence", type=float, default=0.0)
    ap.add_argument("--edit-scale", type=float, default=1.0)
    ap.add_argument("--step-norm", type=float, default=0.8)
    ap.add_argument("--min-pre-shift", type=float, default=0.10)
    ap.add_argument("--boots", type=int, default=10_000)
    a = ap.parse_args()

    # Guard against touching reserved final cohorts
    if any(a.dev_base < start + 400 and a.dev_base + a.worlds > start for start in (2_000_000, 3_000_000)):
        ap.error("Reserved final cohorts (2000000+, 3000000+) are closed until preregistration")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(1)
    model, snap = checkpoint(a.checkpoint, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    ckpt_sha = digest(Path(a.checkpoint).read_bytes())

    t0 = time.time()
    rows, meta = run_matched_assay(
        model,
        n_probe=a.probe_worlds,
        n_calib=a.calib_worlds,
        n_worlds=a.worlds,
        blind=a.blind,
        shape=shape,
        dev_base=a.dev_base,
        persistence=a.persistence,
        edit_scale=a.edit_scale,
        step_norm=a.step_norm,
    )
    summary = summarize_matched_history(rows, min_pre_shift=a.min_pre_shift, boots=a.boots)
    elapsed = time.time() - t0

    row_bytes = json.dumps(rows).encode("utf-8")
    (out / "rows.json").write_bytes(row_bytes)
    manifest = {
        "command": " ".join(sys.argv),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "split": "development",
        "checkpoint": str(a.checkpoint),
        "checkpoint_sha256": ckpt_sha,
        "rows_sha256": digest(row_bytes),
        "seconds": elapsed,
        **meta,
    }
    (out / "summary.json").write_text(json.dumps({"manifest": manifest, "summary": summary}, indent=2) + "\n",
                                      encoding="utf-8")
    compact = {
        "seconds": round(elapsed, 2),
        "eligible_margin": f"{summary['manipulation']['eligible_margin_count']}/{summary['manipulation']['n_worlds']}",
        "pre_shift_common": summary["manipulation"]["pre_shift_common"]["mean"],
        "pre_sham_shift_common": summary["manipulation"]["pre_sham_shift_common"]["mean"],
        "direct_signed_common": summary["conditions"]["direct"]["all"]["common"]["signed_prob_shift_wall"],
        "direct_signed_latent": summary["conditions"]["direct"]["all"]["latent"]["signed_prob_shift_wall"],
        "direct_signed_sham_latent": summary["conditions"]["direct"]["all"]["latent"]["signed_prob_shift_sham"],
        "direct_brier_c_vs_a_latent": summary["conditions"]["direct"]["all"]["latent"]["brier_conflict_minus_agree"],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
