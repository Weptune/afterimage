"""Render a standalone SVG comparison of diagnostic position errors."""
import argparse
import json
from pathlib import Path

OUT = Path("runs/gate-b16-position-trace")
GROUPS = [
    ("Starting image and imagined push", [
        ("DINO patch tokens", "dino"),
        ("Input projection", "imagined_projection"),
        ("After aiming", "imagined_grid_aim"),
        ("After striking", "imagined_grid_strike"),
        ("After first retraction step", "imagined_grid_retract"),
        ("Puck hidden", "imagined_grid_hidden"),
        ("End of silent delay", "imagined_grid_cut")]),
    ("Separate states at the end of the delay", [
        ("Imagined branch difference", "imagined_delta"),
        ("Imagined reference grid", "imagined_reference"),
        ("Imagined memory slots", "imagined_slots_cut"),
        ("Observed memory slots", "observed_slots_cut"),
        ("Observed branch grid", "observed_grid_cut")]),
    ("Imagined second shot and outcome head", [
        ("Terminal grid, center shot", "terminal"),
        ("Convolution 1", "conv_1"), ("Convolution 2", "conv_2"), ("Convolution 3", "conv_3"),
        ("Penultimate features", "penultimate"),
        ("Exit and contact, all shots", "imagined_scores")])]


def draw(out):
    methods = {}
    for f in ("results","follow"):
        methods.update(json.loads((out/(f+".json")).read_text())["methods"])
    navy, muted, teal, orange = "#152f40","#506973","#006e6c","#a1481a"
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="1010" viewBox="0 0 980 1010">',
             '<rect width="100%" height="100%" fill="#fafbf8"/>',
             '<g font-family="Segoe UI,Arial,sans-serif">']
    def text(x,y,s,size=16,color=navy,weight=400,align="start"):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{s}</text>')
    def line(x,y,x2,y2,color,width=1):
        lines.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    def xx(x):
        return 286+8*x
    text(32,36,"AFTERIMAGE    /    64 HELD-OUT LAYOUTS    /    256 HIDDEN STOPS",14,teal,700)
    text(32,77,"Where can we recover the hidden puck position?",30,navy,700)
    text(32,107,"Mean absolute lateral error in mm. Lower is better. Each row uses a separate decoder.",17,muted)
    text(32,143,"●   No push supplied again",16,orange,600)
    text(285,143,"●   Representation with push and home commands",16,teal,600)
    text(843,177,"No push",14,orange,700,"middle")
    text(920,177,"+ Push",14,teal,700,"middle")
    for tick in range(0,61,10):
        text(xx(tick),177,tick,14,muted,400,"middle")
        line(xx(tick),188,xx(tick),942,"#dfe7e7")
    top = 190
    for title,items in GROUPS:
        lines.append(f'<rect x="23" y="{top}" width="934" height="32" rx="5" fill="#e9efee"/>')
        text(32,top+22,title,16,navy,700)
        top+=54
        for label,key in items:
            text(32,top+5,label,16)
            for j,col in enumerate((orange,teal)):
                entry = methods[key+("+push" if j else "")]["fresh"]
                y = top+(-5 if not j else 5)
                lo,hi = entry["y_ci"]
                line(xx(lo),y,xx(hi),y,col,2)
                v = entry["y_mae"]
                lines.append(f'<circle cx="{xx(v)}" cy="{y}" r="4.5" fill="{col}"/>')
                text(843+j*77,top+5,f"{v:.1f}",16,col,600,"middle")
            top+=33
        top-=4
    text(32,967,"Lines show 95% intervals from whole-layout resampling. Position estimates target the stop before the second shot.",14,muted)
    text(32,989,"Grid probes can use home to align patches. Calibrated linear baseline 6.1 mm. Command-only baseline 52.8 mm.",14,muted)
    lines.append("</g></svg>")
    (out/"position.svg").write_text("\n".join(lines),encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    draw(p.parse_args().out)
