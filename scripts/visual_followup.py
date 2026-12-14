"""Predeclared budget check and auxiliary latch objective."""
import torch
import numpy as np
from scripts import visual_scale as vis, visual_movie as movie
from scripts.visual_scale_data import OUT


def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    modes = ("train","dev","paint")
    images = {k:vis.load(k,device) for k in modes}
    for seed in range(1,4):
        if not (OUT/f"gru96_1600_{seed}_steps3600.npz").exists():
            vis.fit("gru96",1600,seed,images,device,steps=3600)
    del images
    data = {k:movie.pack(k,device) for k in modes}
    stats = {e:movie.normalize(data["train"],e) for e in (False,True)}
    raw = data["train"]["full"].view(-1,2,12,16,3)[:,[0,1],7,[7,8],0]
    np.savez(OUT/"red-range.npz", low=raw.amin(0).cpu().numpy(), high=raw.amax(0).cpu().numpy())
    for seed in range(1,4):
        for design in ("event_aux","movie_aux"):
            if not (OUT/f"{design}-{seed}.npz").exists():
                movie.fit(design,seed,data,stats,device)


if __name__ == "__main__":
    run()
