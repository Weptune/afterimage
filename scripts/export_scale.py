"""Bundle measured forecasts, controls and map-pair uncertainty for offline inspection."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


def wilson(successes, count):
    z = 1.959963984540054
    p = successes/count
    center = p+z*z/(2*count)
    radius = z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))
    denominator = 1+z*z/count
    return [max(0,(center-radius)/denominator),min(1,(center+radius)/denominator)]


def export(root, site):
    dirs = ["seed-1729", "seed-1730", "seed-1731", "rgb-geometry", "gru"]
    reports = [json.loads((root / d / "scores.json").read_text()) for d in dirs]
    primary = reports[0]
    assert all(r["cohort_sha256"] == primary["cohort_sha256"] for r in reports)
    data = dict(models=[], pairs=[], queries=primary["queries"], config=primary["config"])
    n = len(primary["pairs"])
    for directory,r in zip(dirs,reports):
        accuracy = np.asarray([p["scores"]["keep"]["own"] for p in r["pairs"]])
        pair_successes = accuracy.all(axis=1).sum(axis=0)
        data["models"].append(dict(name=directory, summary=r["summary"], checks=r["checks"],
                both_lanes_correct_pairs=pair_successes.tolist(),
                both_lanes_wilson95=[wilson(int(s), n) for s in pair_successes],checkpoint=r["checkpoint"]))
    cols = ["anchor","truth","keep","view_swap","gru_swap","full_swap","erase","cached_neighbor","rgb-geometry","gru"]
    data["columns"] = cols
    with np.load(root / dirs[0] / "gallery.npz") as g, np.load(root / "gru/gallery.npz") as base, np.load(root/"rgb-geometry/gallery.npz") as geom:
        gallery = {k:g[k] for k in cols if k not in ("anchor","rgb-geometry","gru")}
        gallery["rgb-geometry"] = geom["keep"]
        baseline = base["keep"]
        anchors = g["anchor"]
        for i,p in enumerate(primary["pairs"]):
            strip = np.stack([np.repeat(anchors[i,:,None],2,axis=1), *[gallery[k][i] for k in cols[1:-1]],
                              baseline[i]],axis=2)
            lanes,queries,columns,h,w,c = strip.shape
            image = Image.fromarray(strip.transpose(1,0,3,2,4,5).reshape(queries*lanes*h,columns*w,c))
            buf = BytesIO()
            image.save(buf,format="PNG")
            record = {k:p[k] for k in ("seed","sign","depth","waits","scores")}
            record["scores"]["gru"] = reports[-1]["pairs"][i]["scores"]["keep"]
            record["scores"]["rgb-geometry"] = reports[-2]["pairs"][i]["scores"]["keep"]
            record["sprite"] = b64encode(buf.getvalue()).decode("ascii")
            data["pairs"].append(record)
    dest = site / "scale-data.js"
    dest.write_text("window.afterimageScale="+json.dumps(data,separators=(",",":"))+";\n")
    (root/"summary.json").write_text(json.dumps(dict(models=data["models"], cohort_sha256=primary["cohort_sha256"],
                                    pairs=n,queries=primary["queries"],config=data["config"]), indent=2))
    evidence = site / "scale-evidence.zip"
    with zipfile.ZipFile(evidence,"w",zipfile.ZIP_DEFLATED) as z:
        for d in dirs:
            z.write(root / d / "scores.json", d+"/scores.json")
        z.write(root/"cohort/cohort.json","cohort.json")
        z.writestr("results.json",json.dumps(data["models"],indent=2))
    # A standalone copy opens directly from disk without a web server.
    html = (site / "scale.html").read_text(encoding="utf-8")
    html = html.replace('<script src="scale-data.js"></script>', '<script>'+dest.read_text()+'</script>')
    html = html.replace('<script src="scale.js"></script>', '<script>'+(site/"scale.js").read_text(encoding="utf-8")+'</script>')
    html = html.replace('href="scale-evidence.zip"', 'href="data:application/zip;base64,'+b64encode(evidence.read_bytes()).decode("ascii")+'"')
    film = site/"wall-transplant.mp4"
    if film.exists():
        html = html.replace('href="wall-transplant.mp4"', 'download="wall-transplant.mp4" href="data:video/mp4;base64,'+b64encode(film.read_bytes()).decode("ascii")+'"')
    else:
        html = html.replace('<p><a href="wall-transplant.mp4">Watch the first pair’s memory swap</a></p>', '')
    (root/"afterimage-wall-study.html").write_text(html,encoding="utf-8")
    print("Exported",n,"pairs",evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("site", type=Path)
    args=parser.parse_args()
    export(args.root,args.site)
