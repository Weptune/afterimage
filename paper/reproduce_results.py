"""Run from the extracted evidence bundle with Python and NumPy installed."""
import json
import sys
from pathlib import Path

sys.modules["torch"] = None

from scripts.confirmatory_r3_cd import verify_cd_verdict
from scripts.reproduce_round3_table import compute_round3_summary

LOCK = "8b433b3b21204db966c89651110ae4fb7ae364f8bdb23c6eb1635b6c737b9136"


def main():
    evidence = Path("docs/evidence/confirmatory-r3-cd")
    c, d = (Path(f"runs/final-r3-cohort{k}") for k in "CD")
    verdict = verify_cd_verdict(c, d, manifest_path=Path("docs/confirmatory_r3_cd_manifest.json"),
                                expected_lock_sha256=LOCK)
    if verdict != json.loads((evidence / "verdict.json").read_bytes()):
        raise ValueError("Reconstructed verdict differs from the published verdict")
    for cohort, directory in (("C", c), ("D", d)):
        summary = compute_round3_summary(directory)
        if summary != json.loads((evidence / f"cohort{cohort}_summary.json").read_bytes()):
            raise ValueError(f"Reconstructed cohort {cohort} differs from the published summary")
    print(f"{verdict['verdict']}: reproduced both cohort summaries and the full locked verdict.")


if __name__ == "__main__":
    main()
