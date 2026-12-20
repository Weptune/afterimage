"""Interactive layer and data comparison using recorded held-out shots."""
import argparse
import json
from pathlib import Path

import numpy as np

from .dino_precision_data import OUT
from .score_gate_b15 import TRIPLETS
from .view_puck_position import PAGE, png

NAMES = {"patch":"Patch embedding","block1":"Block 1","block3":"Block 3","block6":"Block 6",
         "block9":"Block 9","final":"Final tokens","registered":"Final · interpolated"}


def build(out):
    s = json.loads((out/"results.json").read_text())["new"]
    m = s["methods"]
    labels = {k+tag:label+suffix for tag,suffix in (("_aug"," · shifts"),(""," · original"))
              for k,label in NAMES.items()}
    labels.update(rgb="Color detector",direct="Direct DINO → stop",ideal="True start",swap="Swapped starts")
    rows = []
    for i in range(64):
        base = out/"holdout"
        with np.load(base/f"inputs_{i:03d}.npz") as f:
            images = [png(im) for im in f["rgb"]]
        with np.load(base/f"labels_{i:03d}.npz") as f:
            counts = f["exits"][:,TRIPLETS].sum(-1)
        choices = {k:[m[k][field][i] for field in ("predicted_y","aim_mm","selected_exits")]
                   for k in labels}
        rows.append(dict(images=images,models=choices,counts=counts.tolist(),short=s["limited"][i],
                         truth=np.array(s["hidden"])[i,:,1].tolist()))
    page = PAGE.replace("Milestone 01","Frozen DINO · precision").replace(
        "Where did the puck stop?","How precise are the frozen features?")
    left,right = page.index("<option"),page.index("</select>",page.index("<option"))
    menu = "".join('<option value="'+k+'"'+(' selected' if k=="block3_aug" else '')+
                   '>'+v+'</option>' for k,v in labels.items())
    page = page[:left]+menu+page[right:]
    start = page.index("The image rule")
    page = (page[:start]+"The direct DINO control predicts the stop directly. The other rows pass a "
            "starting position into the same frozen one-push predictor."+page[page.index("</small>",start):])
    table = """<section style="overflow:auto"><header>Initial lateral position error · 128 unseen starts</header>
    <p>Lower is better. Select any bar to inspect its shot decisions below.</p>
    <table style="width:100%;text-align:left;min-width:550px"><tr><th>Feature</th>
    <th>Original training frames</th><th>With training shifts</th></tr>"""
    for key,label in NAMES.items():
        table += f'<tr><td>{label}</td>'
        for tag,color in (("","#c76d44"),("_aug","#20816f")):
            k = key+tag
            y = m[k]["initial"]["y"]
            table += (f'<td style="width:35%"><button data-method="{k}" style="width:100%;padding:4px;'
                      'text-align:left;background:transparent;border:0"><span style="display:inline-block;'
                      f'background:{color};width:{30*y:.1f}%;height:12px"></span> {y:.2f} mm</button></td>')
        table += '</tr>'
    table += """</table><small>Training shifts use translated copies of the same images. Each evaluation image is encoded once.
    Block 3 with shifts was selected on development layouts. The color detector averages 0.60 mm here.</small></section>"""
    page = page.replace("<nav>",table+'<nav>').replace('<section><b id="status">',
                                                       '<section><header id="which"></header><b id="status">')
    page = page.replace('function draw(){','''document.querySelectorAll("[data-method]").forEach(btn=>{
 btn.onclick=()=>{method.value=btn.dataset.method;draw()}
})
function draw(){
 el("which").textContent=method.options[method.selectedIndex].textContent''')
    (out/"layers.html").write_text(page.replace("__ROWS__",json.dumps(rows,separators=(",",":"))),
                                    encoding="utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    build(p.parse_args().out)
