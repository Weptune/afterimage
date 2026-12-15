"""Replicate model selection and generate independent uniform-action audit data."""
import numpy as np
from scripts.unnamed_fit import OUT,collect,sweep


def run():
    rng = np.random.default_rng(17451)
    with np.load(OUT/"observations.npz") as f:
        data = f["intact"]
    def shuffle(x):
        return rng.permutation(x.ravel()).reshape(x.shape)
    pooled = np.concatenate([shuffle(data[:256]),shuffle(data[256:])])
    np.savez_compressed(OUT/"pooled.npz",pairs=pooled)
    sweep(pooled,"pooled")
    for j in (1,2):
        logs,_ = collect(17000+j)
        np.savez_compressed(OUT/f"repeat-{j}.npz",pairs=logs["intact"])
        sweep(logs["intact"],f"repeat-{j}")
    logs,meta = collect(17471,256)
    np.savez_compressed(OUT/"uniform-test.npz",**logs,**meta)


if __name__=="__main__":
    run()
