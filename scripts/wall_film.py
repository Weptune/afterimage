"""Render a short film from the primary recorded trial on the first selected map."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from afterimage.video import _font


def render(root, output):
    with np.load(root/"cohort/frames.npz") as data:
        seen = data["contexts"][0]
    record = json.loads((root/"seed-1729/scores.json").read_text())["pairs"][0]
    with np.load(root/"seed-1729/gallery.npz") as data:
        views = {k:data[k][0,:,0] for k in ("truth","keep","view_swap","erase")}
    labels = [("World A",54),("World B",560)]
    title, caption, small = _font(43,serif=True), _font(23), _font(18)

    def slide(heading, subtitle, left_right, footer, timeline):
        im=Image.new("RGB",(1024,680),"#171815")
        d=ImageDraw.Draw(im)
        d.text((52,28),"afterimage   /   wall memory",font=caption,fill="#e9c6a3")
        d.text((52,74),heading,font=title,fill="#fff8ec")
        d.text((54,139),subtitle,font=small,fill="#d2d0bf")
        for i,(label,x) in enumerate(labels):
            d.text((x,198),label,font=caption,fill="#f0eddd")
            frame=Image.fromarray(left_right[i]).resize((408,272),Image.Resampling.NEAREST)
            im.paste(frame,(x,238))
        d.text((54,540),footer,font=small,fill="#f3cd9d")
        d.line((54,602,960,602),fill="#494b43",width=3)
        d.line((54,602,54+int(906*timeline),602),fill="#e5bc98",width=3)
        d.text((54,626),f"Map {record['seed']}   /   first qualifying pair   /   initialization 1729",font=small,fill="#bebeb0")
        return im
    stages = [
        ("Same starting image","The two worlds differ by one wall.",seen[0],"The anchor pixels are identical.",2),
    ]
    for i in range(1,5):
        stages.append(("Look to the right",f"Observed bearing {i*30} degrees. The camera samples every second turn.",
                       seen[i],"Each observed heading is stored as 384 learned values.",0.65))
    angle=(record["depth"]-1)*15
    stages.extend([
        ("Back at the anchor","The camera disconnects here.",seen[0],"A full blind rotation and a detour precede the query.",2.3),
        ("The actual walls",f"Ground truth at {angle} degrees. This angle was withheld during observation.",
         views["truth"],"These frames are scoring targets.",2.6),
        ("Keep the visual memories","Both blind forecasts recover the wall from their own world.",views["keep"],
         "The model reconstructs this angle using neighboring remembered views.",3.1),
        ("Swap the visual memories","The same actions now produce the other world's wall.",views["view_swap"],
         "Only the stored visual codes were exchanged between the two worlds.",3.1),
        ("Erase the history","With the same anchor and no remembered side views, the forecasts converge.",views["erase"],
         "Across 128 pairs, the intact model chose 256 of 256 withheld walls.",3.1),
    ])
    fps=24
    width,height=1024,680
    if output.exists():
        raise FileExistsError(output)
    command=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r",str(fps),
             "-i","-","-an","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart","-n",str(output)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for i,(title_text,sub,frames,footer,seconds) in enumerate(stages):
            raw=slide(title_text,sub,frames,footer,(i+1)/len(stages)).tobytes()
            for _ in range(round(seconds*fps)):
                proc.stdin.write(raw)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Film export failed")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    render(args.root,args.output)
