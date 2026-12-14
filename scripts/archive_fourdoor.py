"""Copy finished four-door results into the tracked evidence folder (rows, summaries, manifests).

    python -m scripts.archive_fourdoor
"""
import gzip
import json
import shutil
from pathlib import Path

SRC = Path("runs/fourdoor")
DST = Path("docs/evidence/fourdoor-development")


def gz(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".gz":
        shutil.copyfile(src, dst)
    else:
        with open(src, "rb") as a, gzip.open(dst, "wb") as b:
            shutil.copyfileobj(a, b)


def main():
    n = 0
    for group in ("parity", "time"):
        for d in sorted((SRC / group).glob("*")):
            if not (d / "summary.json").exists():
                continue
            out = DST / f"{group}_runs" / d.name
            out.mkdir(parents=True, exist_ok=True)
            for f in ("summary.json", "manifest.json"):
                shutil.copyfile(d / f, out / f)
            gz(d / "rows.csv.gz", out / "rows.csv.gz")
            n += 1
    for name, path in (("symbolic_parity", SRC / "symbolic/parity/rows.csv.gz"), ("symbolic_parity_long", SRC / "symbolic/parity-long/rows.csv.gz"), ("noisy_lamp", SRC / "noisy/lamp/rows.csv"),
                       ("noisy_parity_lamp", SRC / "noisy/parity-lamp/rows.csv"), ("noisy_parity_numeric", SRC / "noisy/parity-numeric/rows.csv"), ("active_v1", SRC / "active/v1/rows.csv"),
                       ("active_v2", SRC / "active/v2/rows.csv"), ("active_v2_long_f2", SRC / "active/v2-long-f2-i1/rows.csv")):
        if path.exists():
            gz(path, DST / name / "rows.csv.gz")
            man = path.parent / "manifest.json"
            if man.exists():
                shutil.copyfile(man, DST / name / "manifest.json")
            n += 1
    print(f"archived {n} items")


if __name__ == "__main__":
    main()
