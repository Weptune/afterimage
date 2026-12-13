"""Is door identity present in the trained encoders, and does the spatial comparison point at it?

For each development episode, this script encodes the first view, the second view and the return glimpse with a
checkpoint's encoder. It then fits one logistic probe on half the scenes and tests it on the
other half. The probe predicts which earlier view shows the returned door from
|code(return) - code(view)| for both views. The probe budget is identical for every encoder:
the same features, the same split, 300 full-batch L-BFGS steps and the same L2 penalty. A
randomly initialized encoder of the same architecture is the reference. For the spatial
variant, the unfitted comparison score is also checked to see whether it ranks the returned
door's earlier view higher.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.door_world_model import SpatialMatchWorldModel, build_model
from afterimage.model import observation_tensor

ARMS = ("stable", "repainted", "partly_covered", "fully_hidden")


def frames_for(data):
    inputs = np.load(data / "dev" / "inputs.npy", mmap_mode="r")
    meta = json.loads((data / "dev" / "rows.json").read_text())
    per = inputs.shape[1]
    triples, labels, arms, scenes = [], [], [], []
    for s in range(len(inputs)):
        m0 = meta[s * per]
        p, r = m0["pre_wait"], m0["return_index"]
        for c in range(0, per, 2):           # one fork per episode: inputs are identical up to the glimpse
            m = meta[s * per + c]
            triples.append(np.stack([inputs[s, c, p], inputs[s, c, p + 6], inputs[s, c, r]]))
            labels.append(1 - m["swap"])          # 0: A returned (first view), 1: B returned (second view)
            arms.append(m["arm"])
            scenes.append(s)
    return np.stack(triples), np.array(labels), np.array(arms), np.array(scenes)


@torch.no_grad()
def encode(model, triples):
    codes, scores = [], []
    for chunk in np.array_split(triples, max(1, len(triples) // 512)):
        x = observation_tensor(torch.from_numpy(chunk.reshape(-1, 48, 64, 3)), "cpu")
        codes.append(model.encoder(x).view(len(chunk), 3, -1).numpy())
        if isinstance(model, SpatialMatchWorldModel):
            proj, weights = model._maps(x)
            proj = proj.view(len(chunk), 3, *proj.shape[1:])
            weights = weights.view(len(chunk), 3, *weights.shape[1:])
            history = proj[:, :2]
            scores.append(model._row((proj[:, 2], weights[:, 2]), history).numpy())
    return np.concatenate(codes), (np.concatenate(scores) if scores else None)


def probe(codes, labels, train, test, steps=300, l2=1e-3):
    feats = np.concatenate([np.abs(codes[:, 2] - codes[:, 0]), np.abs(codes[:, 2] - codes[:, 1])], axis=1)
    mu, sd = feats[train].mean(0), feats[train].std(0) + 1e-6
    x = torch.from_numpy((feats - mu) / sd).float()
    y = torch.from_numpy(labels).float()
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")
    tr = torch.from_numpy(train)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x[tr] @ w + b, y[tr]) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        pred = ((x @ w + b) > 0).numpy().astype(int)
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["whole_frame", "selective", "spatial", "tagged"])
    parser.add_argument("--checkpoint", action="append", default=[], metavar="VARIANT=PATH",
                        help="Probe these checkpoints instead of runs/s1729-<variant>/step-006000.pt")
    args = parser.parse_args()
    torch.set_num_threads(2)
    triples, labels, arms, scenes = frames_for(args.data)
    train = scenes < scenes.max() // 2 + 1
    test = ~train
    models = {}
    torch.manual_seed(1729)
    models["random_init"] = build_model("spatial")
    chosen = [tuple(c.split("=", 1)) for c in args.checkpoint] or [
        (v, args.runs / f"s1729-{v}" / "step-006000.pt") for v in args.variants]
    for v, path in chosen:
        path = Path(path)
        if path.exists():
            snap = torch.load(path, map_location="cpu", weights_only=True)
            m = build_model(v)
            m.load_state_dict(snap["model"])
            models[v] = m
    result = dict(train_scenes=int(len(np.unique(scenes[train]))), test_scenes=int(len(np.unique(scenes[test]))),
                  probe="logistic on |code(return)-code(view)| for both views; 300 L-BFGS steps, L2 1e-3", models={})
    for name, model in models.items():
        model.eval()
        codes, scores = encode(model, triples)
        pred = probe(codes, labels, train, test)
        entry = {arm: float((pred[test & (arms == arm)] == labels[test & (arms == arm)]).mean()) for arm in ARMS}
        entry["train_all"] = float((pred[train] == labels[train]).mean())
        if scores is not None:
            choice = scores.argmax(1)
            entry["spatial_score_identity"] = {arm: float((choice[arms == arm] == labels[arms == arm]).mean()) for arm in ARMS}
        result["models"][name] = entry
        print(name, json.dumps(entry), flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
