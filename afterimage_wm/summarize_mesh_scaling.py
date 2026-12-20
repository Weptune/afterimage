"""Validate the two width sweeps and refresh the offline report, without a GPU."""
import csv
import json
import math
import statistics
from pathlib import Path

DEST = Path(__file__).resolve().parents[1]/"docs/evidence/afterimage-mesh-scaling"
WIDTHS = (96,192,416,832,1344,1888)
SIZES = (301288,1117288,5028328,19746408,51164776,100631784)
WORLDS = ("terraces","house","ruins","courtyard","valley","lounge","town","city","hall","quarters")


def load_results():
    baseline = None
    shape = {}
    summary = []
    for packed in (False, True):
        for w, params in zip(WIDTHS, SIZES):
            filename = f"width-{w}" + ("-packed" if packed else "") + ".json"
            data = json.loads((DEST/filename).read_text())
            assert (data["width"], data["params"], data["packed"]) == (w, params, packed)
            shared = {k:data[k] for k in ("input_sha256","device","torch","seed","precision","depth","head_width")}
            baseline = baseline or shared
            assert baseline == shared
            cases = data["cases"]
            expected = [(name, 2, batch, 1, 0) for name in WORLDS for batch in (128,512)]
            expected += [("city",n,b,1,0) for n,b in ((2,1),(2,32),(2,1024),(8,128),(16,128),(32,128),(64,32))]
            expected += [("city",2,128,c,l) for c,l in ((4,0),(1,2),(5,0))]
            if packed:
                expected += [("city",n,32,1,0) for n in (8,16,32)]
            assert len(cases) == len(expected), filename
            groups = {}
            for row, key in zip(cases, expected):
                assert "error" not in row and tuple(row[k] for k in ("world","bodies","batch","copies","levels")) == key
                name, bodies, batch, copies, levels = key
                geometry = (row["cells"], row["triangles"])
                assert geometry == shape.setdefault(key, geometry)
                samples = row["samples_ms"]
                menu = batch == 512
                assert row["plans"] == (3553 if menu else batch)
                assert len(samples) == (4 if menu else 20)
                assert all(t>0 and math.isfinite(t) for t in samples)
                assert row["median_ms"] == round(statistics.median(samples),3)
                label = ("city subdivided" if levels else f"city × {copies**2}" if copies>1 else name)
                groups[label,bodies,row["plans"]] = [row]
                if bodies == 2 and batch in (128,512) and levels==0 and copies==1:
                    groups.setdefault(("all 10 imports", bodies, row["plans"]), []).append(row)
            for (world,n,plans), group in groups.items():
                times = sorted(v for r in group for v in r["samples_ms"])
                summary.append(dict(mode="precast" if packed else "original", width=w, params=params,
                    world=world,bodies=n,plans=plans,count=len(times),
                    median_ms=round(statistics.median(times),3),
                    p95_ms=times[math.ceil(.95*len(times))-1], max_ms=times[-1],
                    under_33ms=sum(t<=33 for t in times), under_100ms=sum(t<=100 for t in times),
                    setup_median_ms=round(statistics.median(r["setup_ms"] for r in group),3),
                    setup_max_ms=max(r["setup_ms"] for r in group),
                    setup_peak_mib=max(r["setup_mib"] for r in group),
                    reserved_mib=max(r["reserved_mib"] for r in group)))
    return summary


def main():
    rows = load_results()
    with (DEST/"summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    # Keep the HTML standalone so a browser can open it without a local web server.
    template = Path(__file__).with_name("mesh_scaling_template.html").read_text(encoding="utf-8")
    chart = template.replace("/*MEASUREMENTS*/",json.dumps(rows, ensure_ascii=True, separators=(",",":")))
    (DEST/"compare.html").write_text(chart,encoding="utf-8")
    for r in rows:
        if r["world"]=="all 10 imports":
            print(r["mode"],r["params"],r["plans"],r["median_ms"],r["p95_ms"],r["max_ms"])


if __name__=="__main__":
    main()

