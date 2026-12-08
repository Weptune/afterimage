"""Build a self-contained portable handoff archive with git bundle, weights, raw rows, figures, and SHA-256 sums."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import zipfile

SEEDS = (1729, 1730, 1731, 1732, 1733)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_run_files(root: Path, *, include_v2: bool = False) -> list[Path]:
    files: list[Path] = []
    # 1. Replication weights, manifests, training histories, and raw rows (exclude bulky dataset .npy frames and old zip)
    rep = root / "runs" / "replication-20261208"
    for s in SEEDS:
        sd = rep / f"s{s}"
        files.append(sd / "data" / "manifest.json")
        files.append(sd / "sequence" / "training.json")
        files.append(sd / "sequence" / "step-003000.pt")
        for sub in ("dev-0", "dev-0.9"):
            files.append(sd / sub / "rows.json")
            files.append(sd / sub / "summary.json")
        files.append(sd / "blind-readout.json")
        files.append(sd / "paired-blind.json")

    # 2. Failed matched-history pilot (preserved)
    for arm in ("0", "0.9"):
        for name in ("rows.json", "summary.json"):
            p = root / "runs" / "matched-history-20261208" / f"s1729-p{arm}" / name
            if p.exists():
                files.append(p)

    # 3. Verified five-seed matched-history study
    for arm in ("0.0", "0.9"):
        for s in SEEDS:
            for name in ("rows.json", "summary.json"):
                files.append(root / "runs" / "matched-history-v2-20261208" / f"s{s}-p{arm}" / name)

    # 4. Verified five-seed one-glance reality-check benchmark (cohort 1850000)
    for dream in ("own", "swap"):
        for s in SEEDS:
            for name in ("rows.json", "manifest.json"):
                files.append(root / "runs" / "reality-check-20261208" / f"rc-s{s}-{dream}" / name)

    # 5. Verified five-seed post-recontact dark re-emergence study (cohort 1900000)
    for arm in ("0.0", "0.9"):
        for s in SEEDS:
            for name in ("rows.json", "summary.json"):
                files.append(root / "runs" / "dark-reemergence-20261208" / f"s{s}-p{arm}" / name)

    if include_v2:
        # 6. Additional 20 final model checkpoints (blind-gru, transformer-blind, transformer-tagged, transformer-tagged-redark) + training histories
        for run_dir in (
            "blind-gru-20261208",
            "transformer-blind-20261208",
            "transformer-tagged-20261208",
            "transformer-tagged-redark-20261208",
        ):
            for s in SEEDS:
                sd = root / "runs" / run_dir / f"s{s}" / "sequence"
                files.append(sd / "training.json")
                files.append(sd / "step-003000.pt")

        # 7. Dose-response (dev14), evidence-strength (dev15), natural-latency (dev18),
        #    arch-eval (dev16-18), kv-mitigation (dev19), unedited-donor-dark (dev20), and blind-gap-scaling (dev21) raw JSON/JSONL rows & summaries
        for extra_dir in (
            "dose-response-20261208",
            "evidence-strength-20261208",
            "natural-latency-gru-20261208",
            "arch-eval-20261208",
            "kv-mitigation-20261208",
            "unedited-donor-dark-20261208",
            "blind-gap-scaling-20261208",
        ):
            base = root / "runs" / extra_dir
            if not base.exists():
                raise FileNotFoundError(f"Missing v2 run directory: {base}")
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix in (".json", ".jsonl"):
                    files.append(p)

    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected handoff files: {missing[:5]} (total {len(missing)})")
    return files


def build_archive(root: Path, out_dir: Path, branch: str = "codex/dream-study-handoff", *, include_v2: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "afterimage.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle_path), branch], cwd=root, check=True)
    subprocess.run(["git", "bundle", "verify", str(bundle_path)], cwd=root, check=True)

    zip_name = "afterimage-handoff-v2-20261208.zip" if include_v2 else "afterimage-handoff-20261208.zip"
    zip_path = out_dir / zip_name
    sums: dict[str, str] = {}

    v2_block = (
        "- `runs/blind-gru-20261208/`, `runs/transformer-blind-20261208/`, `runs/transformer-tagged-20261208/` (15 final checkpoints + training histories)\n"
        "- `runs/dose-response-20261208/` (dev14 persistence floor) & `runs/evidence-strength-20261208/` (dev15 SNR overwrite)\n"
        "- `runs/arch-eval-20261208/` (20-model unified benchmark across dev16-dev18)\n"
        "- `runs/kv-mitigation-20261208/` (dev19 10-Transformer KV provenance policies)\n"
        "- `runs/unedited-donor-dark-20261208/` (dev20 100% unedited donor-swap dark re-emergence)\n"
    ) if include_v2 else ""

    start_here = (
        f"# Afterimage portable handoff ({'v2, 20 models' if include_v2 else 'v1'}, 8 December 2026)\n\n"
        "Contains the `codex/dream-study-handoff` Git bundle, trained checkpoints "
        "(seeds 1729–1733), dataset manifests, training histories, and every raw development row for:\n"
        "- `runs/replication-20261208/` (donor-swap replication & paired blind readout)\n"
        "- `runs/matched-history-20261208/` (preserved failed difference-of-means pilot, cohort 1700000)\n"
        "- `runs/matched-history-v2-20261208/` (verified 5-seed matched-history study, cohort 1800000)\n"
        "- `runs/reality-check-20261208/` (verified 5-seed one-glance benchmark, cohort 1850000)\n"
        "- `runs/dark-reemergence-20261208/` (verified 5-seed dark re-emergence study, cohort 1900000)\n"
        f"{v2_block}\n"
        "Final cohorts A (`2000000+`) and B (`3000000+`) remain untouched.\n\n"
        "## Restore and verify\n\n"
        "```powershell\n"
        "git clone -b codex/dream-study-handoff afterimage.bundle afterimage\n"
        "Copy-Item -Recurse runs afterimage/\n"
        "Set-Location afterimage\n"
        "powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Device cpu\n"
        "$py = '.\\.venv-cpu\\Scripts\\python.exe'\n"
        "& $py -m unittest discover -s tests -v\n"
        "& $py -m scripts.report_replication runs/replication-20261208 runs/replication-20261208/recomputed-check.json\n"
        "& $py -m scripts.report_matched_history runs/matched-history-v2-20261208 runs/verify-mh\n"
        "& $py -m scripts.benchmark_reality_check runs/reality-check-20261208\n"
        "& $py -m scripts.report_dark_reemergence runs/dark-reemergence-20261208 runs/verify-dr\n"
        "& $py -m scripts.report_arch_comparison\n"
        "```\n"
    ).encode("utf-8")

    run_files = collect_run_files(root, include_v2=include_v2)
    figures = [
        ("carryover.png", root / "docs/evidence/dream-replication-20261208/carryover.png"),
        ("matched_history.png", root / "docs/evidence/matched-history-20261208/matched_history.png"),
        ("dark_reemergence.png", root / "docs/evidence/dark-reemergence-20261208/dark_reemergence.png"),
    ]
    if include_v2:
        figures += [
            ("dose_response.png", root / "docs/evidence/dose-response-20261208/dose_response.png"),
            ("evidence_strength.png", root / "docs/evidence/evidence-strength-20261208/evidence_strength.png"),
            ("arch_dark_reemergence.png", root / "docs/evidence/arch-compare-20261208/arch_dark_reemergence.png"),
            ("kv_mitigation_comparison.png", root / "docs/evidence/arch-compare-20261208/kv_mitigation_comparison.png"),
            ("attention_mass_mechanism.png", root / "docs/evidence/arch-compare-20261208/attention_mass_mechanism.png"),
            ("scaling_and_redark_mechanism.png", root / "docs/evidence/arch-compare-20261208/scaling_and_redark_mechanism.png"),
            ("arch_summary_matrix.png", root / "docs/evidence/arch-compare-20261208/arch_summary_matrix.png"),
        ]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        def add_bytes(arcname: str, payload: bytes):
            zf.writestr(arcname, payload)
            sums[arcname] = sha256_bytes(payload)

        def add_file(arcname: str, path: Path):
            data = path.read_bytes()
            zf.writestr(arcname, data)
            sums[arcname] = sha256_bytes(data)

        add_bytes("START-HERE.md", start_here)
        add_file("afterimage.bundle", bundle_path)
        for arc, fig in figures:
            add_file(arc, fig)
        for f in run_files:
            arc = f.relative_to(root).as_posix()
            add_file(arc, f)
        zf.writestr("SHA256SUMS.json", (json.dumps(sums, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    zip_sha = sha256_bytes(zip_path.read_bytes())
    (out_dir / f"{zip_name}.sha256").write_text(f"{zip_sha}  {zip_path.name}\n", encoding="utf-8")
    print(json.dumps({
        "zip": str(zip_path),
        "bytes": zip_path.stat().st_size,
        "files": len(sums) + 1,
        "sha256": zip_sha,
    }, indent=2))
    return zip_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/handoff-20261208"))
    ap.add_argument("--branch", default="codex/dream-study-handoff")
    ap.add_argument("--v2", action="store_true", help="Include 20-model cross-architecture weights, dev14-20 raw rows, and figures")
    a = ap.parse_args()
    build_archive(Path.cwd(), a.out_dir, a.branch, include_v2=a.v2)


if __name__ == "__main__":
    main()
