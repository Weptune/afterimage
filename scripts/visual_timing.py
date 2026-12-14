"""Follow-up controls for event labels and normalization in the latch predictor."""
import torch
from scripts.visual_scale_data import OUT
from scripts import visual_movie as movie


def summarize(block):
    summaries = []
    for ids in torch.arange(len(block["codes"]),device=block["codes"].device).split(256):
        x,_ = movie.inputs(block,ids,False)
        valid = x.amax(-1,keepdim=True)>0
        low = x.masked_fill(~valid,torch.inf).amin(1)
        avg = x.sum(1)/valid.sum(1)
        summaries.append(torch.stack([low,avg,x.amax(1)],1))
    return torch.cat(summaries)


def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {k:movie.pack(k,device) for k in ("train","dev","paint")}
    common = movie.normalize(data["train"],False)
    for key in ("shared_aux","slots_aux","event_paired","event_joint","pool_aux","pool_common_aux","pool_full","pool_paired","pool_joint"):
        stats = {True:common, False:common}
        if key == "pool_aux":
            for block in data.values():
                block["summary"] = summarize(block)
        if (key.startswith("pool") and key != "pool_common_aux") or key in ("event_paired","event_joint"):
            stats[True] = movie.normalize(data["train"],True)
        for seed in range(1,4):
            if not (OUT/f"{key}-{seed}.npz").exists():
                movie.fit(key,seed,data,stats,device)


if __name__ == "__main__":
    run()
