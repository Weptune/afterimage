"""Score each continuously optimized layout with all five actual readers on fresh scenes."""
import json
import numpy as np
import torch

from mujoco_afterimage import factor_ttt as study
from mujoco_afterimage.inspector_zoo import INSP_DIR, build_backbone, query_inspector


def basis(model, data, device):
    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    with torch.no_grad():
        return model.basis(*(torch.from_numpy(data[k]).to(device) for k in keys)).cpu().numpy()


def measure(bench, scenes, actions, readers, device):
    frames, indices = [], []
    for j, (scene, act) in enumerate(zip(scenes, actions)):
        if act["use_clamp"]:
            continue
        xy = (scene.frag_x, scene.frag_y)
        objects = [study.MetaObstacle(*pos, ob.hx, ob.hy, ob.hz, ob.has_red_band)
                   for pos, ob in zip(act["obs_xy"], scene.obstacles)]
        for state in (0, 1):
            bench.set_scene(scene.cam, xy, act["frag_yaw"], objects, scene.light_pos, status=state, cast_shadows=True)
            rng = np.random.default_rng([scene.scene_id, state])
            frames.append(study.crop_connector_roi(bench.render(rng=rng), scene.cam, xy))
            indices.append((j, state))
    result = []
    for spec, net in zip(study.TEST_INSPECTORS, readers):
        reps = np.full((len(scenes), 2), 2, dtype=int)
        if frames:
            _, predicted = query_inspector(net, spec, np.stack(frames), device)
            for idx, rep in zip(indices, predicted):
                reps[idx] = rep
        result.append([study.score_candidate_from_reps(a, *r) for a, r in zip(actions, reps)])
    return result


def main():
    out = study.EV_DIR / "handoff_identity_audit.json"
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenes = [study.sample_meta_scene(i, split="test_ood") for i in range(187000, 187080)]
    names = [s.name for s in study.TEST_INSPECTORS]
    all_names = [s.name for s in study.INSPECTOR_ZOO]
    readers = []
    for spec in study.TEST_INSPECTORS:
        net = build_backbone(spec.arch, pretrained=False).to(device)
        saved = torch.load(INSP_DIR / (spec.name + ".pt"), weights_only=True, map_location=device)
        net.load_state_dict(saved["state_dict"])
        readers.append(net.eval())
    bench = study.MetaMuJoCoBench(224, 224)
    rows = []
    try:
        with np.load(study.RUN_DIR/"train_meta_rollouts.npz") as train, np.load(study.RUN_DIR/"calibration_probe_pool_32.npz") as pool:
            for seed in study.SEEDS:
                model = study.SE3FactorSurrogate().to(device)
                model.load_state_dict(torch.load(study.RUN_DIR/f"se3_factor_surr_s{seed}.pt",map_location=device,weights_only=True))
                model.eval()
                tr, probes = basis(model, train, device), basis(model, pool, device)
                selected = study.select_d_optimal_probes(probes, 16, reg=0.5)
                cache = {}
                by_context = []
                for name in ["no_probes", *names]:
                    ix = selected if name in names else []
                    reader = all_names.index(name) if ix else 0
                    head = study.fit_map_linear_head(tr, train["reps"], probes[ix], pool["reps"][reader, ix],
                                                     l2_prior=0.6, prior_cache=cache, cache_key="train_prior")
                    actions = study.optimize_factorttt_cont_mpc_batch(model, *head, scenes, device)
                    by_context.append(measure(bench, scenes, actions, readers, device))
                rows.append(by_context)
    finally:
        bench.close()
    # Dimensions: model seed, calibration source, actual reader, scene, metric.
    arr = np.asarray(rows)
    costs = arr[...,0].mean(axis=0)
    matched = np.stack([costs[i+1,i] for i in range(len(names))])
    wrong = (costs[1:].sum(axis=0)-matched)/(len(names)-1)
    summary = {}
    for label, control in (("no_probes",costs[0]),("other_reader",wrong)):
        summary[label] = dict(cost=float(control.mean()), saving=study.paired_bootstrap_ci(control.mean(0),matched.mean(0)))
    result = dict(scene_ids=[s.scene_id for s in scenes], seeds=study.SEEDS, contexts=["no_probes",*names],
                  readers=names, metrics=["total_cost","expected_defect","expected_false_rework"],
                  rows=rows, correct_context_cost=float(matched.mean()), comparisons=summary)
    out.write_text(json.dumps(result,allow_nan=False,separators=(",",":")),encoding="utf8")
    print(result["correct_context_cost"], summary)


if __name__ == "__main__":
    main()
