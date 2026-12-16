"""Matched single-cover extensions. Run train, then val, then test in separate processes."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from verifiable_exec import pri_eval as ev
from verifiable_exec import pri_models as models
from verifiable_exec.pri_env import Economics, get_pri_split_kits, ACT_CLOSE_C0, ACT_FINISH
from verifiable_exec.pri_models import B_EMPTY, B_SUSPECT, B_LOCKED

OUT = models.PRI_OUT
EXTRA = OUT / "extra_models"
KS = (1, 2, 4, 8, 16)
REGIME_SEEDS = dict(default_cam_on=91000, cam_off_zerolog=91000, low_stakes_ood=93000,
                    high_stakes_ood=94000, cheap_lock_ood=95000, expensive_reopen_ood=96000,
                    record_valid_no_jolt=97000, no_interruption=98000)
METRICS = ("ret", "defect", "reopens", "reseats", "locks", "steps", "travel", "escalated", "c0_early")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf8")
    tmp.replace(path)


def load_net(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def broad_costs(rng, vary):
    assert vary
    e = Economics(c_defect=rng.uniform(2, 48), c_reopen=rng.uniform(1, 5.2), c_lock=rng.uniform(.6, 3))
    return e, rng.choice([0., .5, 1.]), "on" if rng.random() < .55 else "off", "actions" if rng.random() < .55 else "none"


def train(device):
    EXTRA.mkdir(exist_ok=True)
    kits = get_pri_split_kits("train")
    for seed in range(3):
        obs = load_net(models.PRIObserverCNN(), models.PRI_MODELS / f"pri_observer_s{5101+seed}.pt", device)
        for label in [f"k{k}" for k in KS] + ["inrange"]:
            path = EXTRA / f"{label}_s{seed}.pt"
            meta = path.with_suffix(".json")
            if meta.exists():
                assert digest(path) == json.loads(meta.read_text())["sha256"]
                continue
            t = time.perf_counter()
            if label == "inrange":
                with patch.object(models, "_sample_train_econ", broad_costs):
                    model = models.train_matched_neural_baseline(kits, obs, True, 5401+seed, device)
            else:
                model, _ = models.train_pri_check_model(kits, obs, 5201+seed, device, n_pairs_per_kit=int(label[1:]))
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - t
            torch.save(model.state_dict(), path)
            save_json(meta, dict(sha256=digest(path), seconds=seconds, parameters=sum(p.numel() for p in model.parameters())))
            print(path.name, round(seconds, 1), flush=True)


def anchor_action(anchor, bs, closed):
    # All three anchors correct torque-detected faults and share the original wake controller.
    for i, state in enumerate(bs):
        if state == B_SUSPECT and (i or not closed):
            return 6+i
    if bs[0] == B_EMPTY:
        return 0
    if anchor == "always_lock" and not closed and bs[0] != B_LOCKED:
        return 3
    if not closed and anchor != "always_defer":
        return ACT_CLOSE_C0
    for i in (1, 2):
        if bs[i] == B_EMPTY:
            return i
    return ACT_FINISH if closed else ACT_CLOSE_C0


def evaluate(split, device):
    out = OUT / f"pri_extra_baselines_{split}.json"
    if out.exists():
        raise FileExistsError(out)
    if split == "test" and not (OUT / "pri_extra_baselines_val.json").exists():
        raise RuntimeError("Complete validation first")
    kits = get_pri_split_kits(split)
    # Use the published design settings from validation. Test outcomes have no role.
    conditions = json.loads((OUT / "pri_wm_val.json").read_text())["conditions"]
    records, audits, files = {}, {}, {}
    for si in range(3):
        obs = load_net(models.PRIObserverCNN(), models.PRI_MODELS / f"pri_observer_s{5101+si}.pt", device)
        flat = np.load(models.PRI_MODELS / f"pri_flat_s{5201+si}.npy")
        frozen = load_net(models.PRICheckModel(), models.PRI_MODELS / f"pri_check_s{5201+si}.pt", device)
        for label in ["always_defer", "always_early", "always_lock", "inrange"] + [f"k{k}" for k in KS]:
            model = frozen
            if label == "inrange" or label.startswith("k"):
                path = EXTRA / f"{label}_s{si}.pt"
                files[path.name] = json.loads(path.with_suffix(".json").read_text())
                assert files[path.name]["sha256"] == digest(path)
                model = load_net(models.MatchedNeuralBaseline(use_cond=True) if label == "inrange" else models.PRICheckModel(), path, device)
            if label.startswith("k"):
                audits[f"{label}_s{si}"] = ev.audit_check_predictions(kits, [obs], [model], .78, device)
            for name, base in REGIME_SEEDS.items():
                if label.startswith("k") and name != "default_cam_on":
                    continue
                cfg = conditions[name]
                args = (Economics(**cfg["econ"]), cfg["p_int"], cfg["cam_access"], cfg["post_close_jolt"], cfg["log_mode"])
                by_kit = []
                for ki, kit in enumerate(kits):
                    trials = []
                    for trial in range(5):
                        ep = base + ki*100 + trial
                        if label == "inrange":
                            row = ev.run_neural_baseline_episode(kit, obs, model, *args, device, ep)
                        elif label.startswith("always"):
                            def choose(self, bs, closed, arm, step):
                                return anchor_action(label, bs, closed)
                            with patch.object(models.PRIPlanner, "choose_pre_action", choose):
                                row = ev.run_pri_planner_episode(kit, obs, model, flat, "pri_wm", *args, .78, device, ep)
                        else:
                            row = ev.run_pri_planner_episode(kit, obs, model, flat, "pri_wm", *args, .78, device, ep)
                        trials.append([row[m] for m in METRICS])
                    by_kit.append(np.mean(trials, axis=0).round(7).tolist())
                records.setdefault(name, {}).setdefault(label, []).append(by_kit)
            print(split, si, label, flush=True)
    save_json(out, dict(split=split, kit_ids=[k.kit_id for k in kits], metrics=METRICS,
                        kit_means=records, audits=audits, files=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train","val","test"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.stage == "train":
        train(device)
    else:
        evaluate(args.stage, device)
