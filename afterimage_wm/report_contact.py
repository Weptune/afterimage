"""Combine independent prediction accuracy with repeated live verifier results."""
import json
from statistics import median
from pathlib import Path

from .assess_triangle_contact import OUT
from .benchmark_chains import verify, WEIGHT, read


def main():
    lock=verify()
    independent=read(OUT/"independent.json")
    reference=read(OUT/"reference.json")
    assert reference["checkpoint"]==lock["files"][WEIGHT]
    rows=independent["rows"]
    by_key={r["key"]:r for r in rows}
    summary={"frozen_sha":lock["files"][WEIGHT],"replay":reference["summary"],
             "independent":independent["summary"],"planning":{}}
    for method in ("planar","learned","material"):
        runs=[read(OUT/f"new-{method}-{i}.json") for i in range(1,4)]
        for data in runs:
            assert data["holdout"] and data["first_attempts"]==4 and data["shortlist"]==128
            assert set(r["key"] for r in data["rows"])==set(by_key)
            assert data["checkpoint"]==(lock["files"][WEIGHT] if method=="learned" else None)
        for group in zip(*(d["rows"] for d in runs)):
            first=group[0]
            assert all((r["key"],r["success"],r["top64"],r["tried"])==
                       (first["key"],first["success"],first["top64"],first["tried"]) for r in group)
            row=by_key[first["key"]]
            row[method]["plan"] = dict(solved=bool(first["success"]),tried=first["tried"],
                ms=median(r["ms"] for r in group))
        summary["planning"][method]={k:median(d["summary"][k] for d in runs) for k in runs[0]["summary"]}
        summary["planning"][method]["rates"]=[d["summary"]["with_setup_per_s"] for d in runs]
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    page=Path(__file__).with_name("contact_view.html").read_text(encoding="utf-8")
    data=json.dumps(dict(rows=rows,planning=summary["planning"]),allow_nan=False).replace("<",r"\u003c")
    (OUT/"compare.html").write_text(page.replace("/*DATA*/",data),encoding="utf-8")
    print(summary["planning"])


if __name__=="__main__":
    main()
