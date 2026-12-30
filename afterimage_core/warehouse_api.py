"""Stateless local sandbox bridge. Each tab owns its own snapshots.

Hardened per track-b-v5-review/NEXT_FOR_NEON.md:
  - Separates raw evidence (observations with obs_layout + mass_kg + timestamps) from inferred analytical state.
  - Switching neural -> analytical fits all recorded observations in chronological order and matches a direct
    analytical run on the same evidence; reports partial/failed fits honestly.
  - Binds every forecast digest & verification ticket to (world_revision, observations_digest, backend,
    checkpoint_sha256, scenario, goal_hash, forecast_digest) and refuses cross-scenario or obsolete checks.
  - Separates reference simulation, fitted-model replay, and neural forecast (refuses generic unfitted
    nominal replay pretending to validate a neural forecast!).
  - Supports side-by-side contender comparison (Nominal vs Analytical vs Neural) on the exact same evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from .counterfactual_engine import CounterfactualEngine, score_forecast_on_goal
from .neural_warehouse import (
    NeuralWarehouseRevisionBackend,
    apply_warehouse_obs_layout,
    capture_warehouse_obs_layout,
    inspect_warehouse_checkpoint,
    simulate_warehouse_nonlinear_belt,
)
from .warehouse_scene import (
    WarehouseHybridRevisionBackend,
    WarehousePhysicsBackend,
    create_warehouse_world,
    infer_warehouse_conveyor_from_recording,
    make_warehouse_action_bank,
    simulate_warehouse_rollout,
)
from .world_model import OperatingMode, UnifiedWorldModel
from .world_state import EpistemicValue, InterventionSpec, ObservationRecord, WorldRepresentation


def _canon_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def number(x, low=-100, high=100):
    if type(x) not in (float, int) or not low <= x <= high:
        raise ValueError(f"Expected a number between {low} and {high}")
    return float(x)


def vector(v, n):
    if not isinstance(v, list) or len(v) != n:
        raise ValueError(f"Expected {n} coordinates")
    return [number(t) for t in v]


def layout(data):
    """Portable input for this planar task, with no forecasts or private simulator state."""
    required = {"schema_version", "start", "conveyor", "barrier", "fragile", "bay", "mass_kg", "friction"}
    if set(data) != required:
        raise ValueError("Expected warehouse layout fields " + ", ".join(sorted(required)))
    w = create_warehouse_world(uuid4().hex, "Imported layout")
    for name, key in [("start", "pkg_01"), ("barrier", "barrier_01"), ("fragile", "fragile_01"), ("bay", "bay_01")]:
        w.entities[key].pose[:3:2] = vector(data[name], 2)
    belt = w.entities["conv_01"]
    x, z, length, width = vector(data["conveyor"], 4)
    belt.pose[:3:2] = x, z
    belt.size[:3:2] = length, width
    belt.machinery_params.update(zone_x=[x - length / 2, x + length / 2], zone_z=[z - width / 2, z + width / 2])
    for key in ("mass_kg", "friction"):
        prop = w.entities["pkg_01"].properties[key]
        prop.value = number(data[key])
        prop.provenance = "imported_layout"
    w.refresh_revision()
    return w.to_dict()


def open_world(data):
    if isinstance(data, str):
        data = json.loads(data)
    if data.get("schema_version") == "warehouse-layout-1":
        data = layout(data)
    w = WorldRepresentation.from_dict(data)
    spec = create_warehouse_world()
    if w.domain != "warehouse" or w.entities.keys() != spec.entities.keys() or len(data["entities"]) != 5:
        raise ValueError("Open a warehouse v2 file with one parcel, conveyor, barrier, fragile crate and bay.")
    if w.active_branch_id not in w.branches:
        raise ValueError("Unknown active branch")
    for entry in w.physical_memory.entries.values():
        if entry.mechanism_signature == "conveyor_load_drift":
            raise ValueError("This legacy demo included a fixed load factor. Import its layout and record fresh trials.")
        if entry.mechanism_signature != "belt_at_mass_v2" or entry.entity_id != "conv_01":
            raise ValueError("Unsupported warehouse memory")
        vector(entry.latent_context, 3)
    for key, e in w.entities.items():
        if e.kind != spec.entities[key].kind:
            raise ValueError("Unexpected warehouse entity type")
        pose = vector(e.pose, 6)
        if any(pose[3:]) or not -1 <= pose[0] <= 9 or abs(pose[2]) > 4:
            raise ValueError("Use axis-aligned warehouse objects within the floor area")
        if min(vector(e.size, 3)) <= 0 or max(e.size) > 10:
            raise ValueError("Invalid warehouse dimensions")
        for name in spec.entities[key].properties:
            number(e.properties[name].value)
    pkg = w.entities["pkg_01"]
    number(pkg.properties["mass_kg"].value, 0.5, 10)
    number(pkg.properties["friction"].value, 0, 1)
    number(w.global_properties["gravity"].value, 0.1, 30)
    belt = w.entities["conv_01"]
    for dim, axis in [(0, "zone_x"), (2, "zone_z")]:
        limits = vector(belt.machinery_params[axis], 2)
        expected = [belt.pose[dim] + sign * belt.size[dim] / 2 for sign in [-1, 1]]
        if max(abs(a - b) for a, b in zip(limits, expected)) > 1e-5:
            raise ValueError("Conveyor bounds must match the visible belt")
    for b in w.branches.values():
        b.verification_status = "unverified"
        b.cached_futures_digest = b.selected_action_id = None
    return w


def reference_run(w, action, dt=0.02, scenario="standard"):
    """Synthetic hidden reference simulation (NEVER exposed to planner except via explicit user trial/probe)."""
    if scenario == "nonlinear_belt":
        return simulate_warehouse_nonlinear_belt(w, action, dt=dt)
    return simulate_warehouse_rollout(
        w, action, dt=dt, override_belt_accel_x=1.15, override_belt_drift_z=1.85, override_load_sens=0.35
    )


def recording(w, raw, scenario="standard"):
    lay = capture_warehouse_obs_layout(w)
    if raw is None:
        act = [5.4, 0.0, 0.1]
        r = reference_run(w, act, scenario=scenario)
        return ObservationRecord(
            uuid4().hex, "Reference belt", act, r["timestamps"], r["path"], r["end_pos"],
            source_kind="simulator_probe",
            mass_kg=w.entities["pkg_01"].properties["mass_kg"].value,
            obs_layout=lay,
        )
    act = vector(raw["action"], 3)
    if act[1] or abs(act[0]) > 20 or abs(act[2]) > 20:
        raise ValueError("Use a horizontal launch command in m/s")
    ts = [number(t, 0, 2) for t in raw["timestamps"]]
    path = [vector(p, 3) for p in raw["actor_path"]]
    if (
        len(path) != len(ts)
        or not 5 <= len(ts) <= 601
        or ts[0] != 0
        or ts[-1] != 2
        or any(a >= b for a, b in zip(ts, ts[1:]))
    ):
        raise ValueError("Supply 5–601 samples with increasing timestamps from 0 to 2 s.")
    pkg = w.entities["pkg_01"]
    if math.dist(path[0], pkg.pose[:3]) > 0.05 or any(abs(p[1] - pkg.pose[1]) > 0.05 for p in path):
        raise ValueError("Align the track with the parcel start and horizontal floor.")
    if "mass_kg" in raw and number(raw["mass_kg"]) != pkg.properties["mass_kg"].value:
        raise ValueError("Set the parcel to the recorded mass before importing.")
    return ObservationRecord(
        uuid4().hex, "Imported track", act, ts, path, path[-1],
        source_kind="sensor_log",
        mass_kg=pkg.properties["mass_kg"].value,
        obs_layout=lay,
    )


def _reset_inferred_belt_props(world: WorldRepresentation) -> None:
    """Clear derived analytical belt estimates while keeping raw observations intact."""
    conv = world.entities["conv_01"]
    conv.properties["belt_accel_x"] = EpistemicValue(0.0, "uncertain", 0.85, "uncalibrated_motor")
    conv.properties["belt_drift_z"] = EpistemicValue(0.0, "uncertain", 0.90, "uncalibrated_alignment")
    conv.properties["load_sensitivity"] = EpistemicValue(0.0, "uncertain", 0.70, "uncalibrated_motor")
    world.physical_memory.entries.pop("mem_conv_01_load_drift", None)


def fit_analytical_from_observations(world: WorldRepresentation) -> dict:
    """Replay ALL raw observations chronologically into analytical belt estimates (honest partial/failed reporting)."""
    if not world.observations:
        return {"fit_status": "no_observations", "fitted_count": 0, "failed": [], "last_inference": None}

    cur_layout = capture_warehouse_obs_layout(world)
    _reset_inferred_belt_props(world)
    fitted = 0
    failed: list[dict] = []
    last_inf = None

    for obs in world.observations:
        # Temporarily evaluate the observation under its observation-time layout & mass!
        w_obs = apply_warehouse_obs_layout(world, obs)
        # Copy current cumulative inferred belt params & physical memory onto w_obs
        w_obs.entities["conv_01"].properties = copy.deepcopy(world.entities["conv_01"].properties)
        w_obs.physical_memory = copy.deepcopy(world.physical_memory)
        try:
            inf = infer_warehouse_conveyor_from_recording(w_obs, obs, [])
            # Propagate updated inferred belt properties & memory back to world (keeping current branch layout!)
            world.entities["conv_01"].properties = copy.deepcopy(w_obs.entities["conv_01"].properties)
            world.physical_memory = copy.deepcopy(w_obs.physical_memory)
            last_inf = inf
            if inf.get("surprise_detected"):
                fitted += 1
        except ValueError as exc:
            failed.append({"obs_id": obs.obs_id, "label": obs.label, "reason": str(exc)})

    # Ensure current branch layout & mass stay intact
    world.entities["pkg_01"].pose = cur_layout["pkg_pose"]
    world.entities["pkg_01"].properties["mass_kg"].value = cur_layout["mass_kg"]
    world.entities["pkg_01"].properties["friction"].value = cur_layout["friction"]
    world.global_properties["gravity"].value = cur_layout["gravity"]
    world.entities["conv_01"].pose = cur_layout["conv_pose"]
    world.entities["conv_01"].size = cur_layout["conv_size"]
    world.entities["conv_01"].machinery_params["zone_x"] = cur_layout["conv_zone_x"]
    world.entities["conv_01"].machinery_params["zone_z"] = cur_layout["conv_zone_z"]
    world.entities["barrier_01"].pose = cur_layout["barrier_pose"]
    world.entities["fragile_01"].pose = cur_layout["fragile_pose"]
    world.refresh_revision()

    if failed and fitted == 0:
        status = "failed"
    elif failed:
        status = "partial"
    else:
        status = "fitted" if fitted > 0 else "unchanged"
    return {"fit_status": status, "fitted_count": fitted, "failed": failed, "last_inference": last_inf}


def _bound_digest(
    *,
    world: WorldRepresentation,
    backend: str,
    checkpoint_sha256: str,
    scenario: str,
    goal: dict,
    forecast_digest: str,
) -> str:
    obs_digest = _canon_hash([o.to_dict() for o in world.observations])
    return _canon_hash({
        "world_revision": world.revision,
        "observations_digest": obs_digest,
        "backend": backend,
        "checkpoint_sha256": checkpoint_sha256,
        "scenario": scenario,
        "goal": goal,
        "forecast_digest": forecast_digest,
    })


def _routes_from_forecasts(forecasts, goal: dict) -> list[dict]:
    routes = []
    for f in forecasts:
        sc = score_forecast_on_goal(f, goal)
        routes.append(dict(
            id=f.action_id, action=f.action, path=f.path,
            hazard=f.hazard_hit, obstacle=f.obstacle_hit,
            uncertainty_m=f.uncertainty_m, invalid_prob=f.invalid_prob,
            approx_clearance=("approximate" in str(f.contact_status)),
            **sc,
        ))
    routes.sort(key=lambda r: (not r["pred_pass"], r["loss"], r["id"]))
    return routes


def _evaluate_contenders(
    world: WorldRepresentation,
    ids: list[str],
    commands: list[list[float]],
    goal: dict,
    scenario: str,
    *,
    simulate_missing_weights: bool = False,
) -> dict:
    """Compute Nominal, Analytical Fit, and Neural 5M on the EXACT SAME world, observations, & goal."""
    # 1. Nominal (zero-belt unmodified baseline)
    w_nom = copy.deepcopy(world)
    _reset_inferred_belt_props(w_nom)
    w_nom.refresh_revision()
    eng_nom = CounterfactualEngine(UnifiedWorldModel(physics_backend=WarehousePhysicsBackend()))
    t0 = time.perf_counter()
    p_nom = eng_nom.imagine(w_nom, ids, commands, goal, mode=OperatingMode.PHYSICS_DOMINANT)
    nom_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    nom_routes = _routes_from_forecasts(p_nom["forecasts"], goal)
    nom_top = nom_routes[0]

    # 2. Analytical fit on raw observations (replayed chronologically!)
    w_ana = copy.deepcopy(world)
    t1 = time.perf_counter()
    ana_fit = fit_analytical_from_observations(w_ana)
    eng_ana = CounterfactualEngine(UnifiedWorldModel(
        physics_backend=WarehousePhysicsBackend(),
        hybrid_backend=WarehouseHybridRevisionBackend(),
        inference_fn=infer_warehouse_conveyor_from_recording,
    ))
    p_ana = eng_ana.imagine(w_ana, ids, commands, goal)
    ana_ms = round((time.perf_counter() - t1) * 1000.0, 2)
    ana_routes = _routes_from_forecasts(p_ana["forecasts"], goal)
    ana_top = ana_routes[0]
    ana_digest = _bound_digest(
        world=w_ana, backend="analytical", checkpoint_sha256="NONE",
        scenario=scenario, goal=goal, forecast_digest=p_ana["ticket"].forecast_digest,
    )

    # 3. Neural 5M revision on raw observations
    ckpt_override = Path("__nonexistent_missing_weights__.pt") if simulate_missing_weights else None
    nb = NeuralWarehouseRevisionBackend(checkpoint_path=ckpt_override)
    eng_nn = CounterfactualEngine(UnifiedWorldModel(physics_backend=WarehousePhysicsBackend(), hybrid_backend=nb))
    p_nn = eng_nn.imagine(world, ids, commands, goal, mode=OperatingMode.HYBRID_REVISION)
    nn_routes = _routes_from_forecasts(p_nn["forecasts"], goal)
    nn_top = nn_routes[0]
    nn_digest = _bound_digest(
        world=world, backend="neural", checkpoint_sha256=nb.last_checkpoint_sha256,
        scenario=scenario, goal=goal, forecast_digest=p_nn["ticket"].forecast_digest,
    )

    return {
        "nominal": {
            "backend": "nominal",
            "id": nom_top["id"], "pred_pass": nom_top["pred_pass"], "dist_m": nom_top["dist_m"],
            "hazard": nom_top["hazard"], "obstacle": nom_top["obstacle"], "path": nom_top["path"],
            "ms": nom_ms, "status": "nominal_zero_belt",
        },
        "analytical": {
            "backend": "analytical",
            "id": ana_top["id"], "pred_pass": ana_top["pred_pass"], "dist_m": ana_top["dist_m"],
            "hazard": ana_top["hazard"], "obstacle": ana_top["obstacle"], "path": ana_top["path"],
            "ms": ana_ms, "fit_status": ana_fit["fit_status"], "failed": ana_fit["failed"],
            "inferred_belt": {
                k: {"value": w_ana.entities["conv_01"].properties[k].value, "status": w_ana.entities["conv_01"].properties[k].status}
                for k in ("belt_accel_x", "belt_drift_z", "load_sensitivity")
            },
            "digest": ana_digest,
            "snapshot": json.dumps(w_ana.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        },
        "neural": {
            "backend": "neural",
            "id": nn_top["id"], "pred_pass": nn_top["pred_pass"], "dist_m": nn_top["dist_m"],
            "hazard": nn_top["hazard"], "obstacle": nn_top["obstacle"], "path": nn_top["path"],
            "uncertainty_m": nn_top["uncertainty_m"], "invalid_prob": nn_top["invalid_prob"],
            "ms": nb.last_timing_ms, "neural_status": nb.last_neural_status,
            "checkpoint_sha256": nb.last_checkpoint_sha256, "device": nb.last_device,
            "digest": nn_digest,
            "snapshot": json.dumps(world.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        },
    }


def run(request):
    t_req0 = time.perf_counter()
    op = request["op"]
    backend = request.get("backend", "analytical")
    if backend not in ("analytical", "neural"):
        raise ValueError("Unsupported backend: choose 'analytical' or 'neural'")
    scenario = request.get("scenario", "standard")
    if scenario not in ("standard", "nonlinear_belt"):
        raise ValueError("Unsupported scenario: choose 'standard' or 'nonlinear_belt'")
    sim_missing = bool(request.get("simulate_missing_weights", False))

    world = create_warehouse_world() if op == "start" else open_world(request["world"])
    ids, commands = make_warehouse_action_bank()

    # If switching into analytical mode on a world that already has raw observations recorded in neural mode,
    # synchronize the analytical estimates chronologically from world.observations!
    fit_report = None
    if backend == "analytical" and op in ("replan", "open") and world.observations:
        # Check if analytical memory already reflects the last observation; if not, re-fit chronologically!
        mem = world.physical_memory.entries.get("mem_conv_01_load_drift")
        last_obs_id = world.observations[-1].obs_id
        if mem is None or last_obs_id not in mem.evidence_obs_ids:
            fit_report = fit_analytical_from_observations(world)

    ckpt_override = Path("__nonexistent_missing_weights__.pt") if sim_missing else None
    neural_backend = NeuralWarehouseRevisionBackend(checkpoint_path=ckpt_override) if backend == "neural" else None

    def _neural_obs_summary(w_cur, obs_cur, _cached):
        w_obs = apply_warehouse_obs_layout(w_cur, obs_cur)
        nom = simulate_warehouse_rollout(w_obs, obs_cur.action, override_belt_accel_x=0.0, override_belt_drift_z=0.0, override_load_sens=0.0)
        err = float(np.linalg.norm(np.asarray(obs_cur.actor_path)[-1] - np.asarray(nom["path"])[-1]))
        return {
            "surprise_detected": err > 0.05,
            "end_error_m": round(err, 4),
            "localized_entity_id": "conv_01" if nom["touched_conveyor"] else None,
            "inferred_params": {},
            "memory_entries_added": [],
            "inference_backend": "neural_evidence_conditioning",
        }

    engine = CounterfactualEngine(UnifiedWorldModel(
        physics_backend=WarehousePhysicsBackend(),
        hybrid_backend=neural_backend if backend == "neural" else WarehouseHybridRevisionBackend(),
        inference_fn=_neural_obs_summary if backend == "neural" else infer_warehouse_conveyor_from_recording,
    ))

    if op == "edit":
        edits = []
        for name, key in [("barrier", "barrier_01"), ("bay", "bay_01"), ("fragile", "fragile_01")]:
            if name in request:
                x, z = vector(request[name], 2)
                pose = list(world.entities[key].pose)
                pose[0], pose[2] = number(x, 0.5, 8.5), number(z, -3.5, 3.5)
                edits.append(dict(entity_id=key, pose=pose))
        if "mass" in request:
            edits.append(dict(entity_id="pkg_01", set_properties={"mass_kg": number(request["mass"], 0.5, 10)}))
        if not edits:
            raise ValueError("No edits supplied")
        branch = uuid4().hex[:12]
        world = world.apply_intervention_on_new_branch(
            InterventionSpec(branch, "Warehouse edit", edits), branch, "Edited layout"
        )

    goal = dict(target_xz=world.entities["bay_01"].pose[:3:2], radius_m=0.65, avoid_hazard=True, avoid_obstacle=True)

    if op == "compare":
        contenders = _evaluate_contenders(world, ids, commands, goal, scenario, simulate_missing_weights=sim_missing)
        return dict(
            op="compare", scenario=scenario, goal=goal,
            world_revision=world.revision, obs_count=len(world.observations),
            contenders=contenders,
            total_ms=round((time.perf_counter() - t_req0) * 1000.0, 2),
        )

    plan_mode = OperatingMode.HYBRID_REVISION if (backend == "neural" and world.observations) else None
    plan = engine.imagine(world, ids, commands, goal, mode=plan_mode)
    ckpt_sha = neural_backend.last_checkpoint_sha256 if neural_backend is not None else "NONE"
    cur_digest = _bound_digest(
        world=world, backend=backend, checkpoint_sha256=ckpt_sha,
        scenario=scenario, goal=goal, forecast_digest=plan["ticket"].forecast_digest,
    )
    extra: dict = {}

    if op in ("probe", "observe", "use_trial"):
        if op == "use_trial":
            if request["digest"] != cur_digest:
                raise ValueError("This trial belongs to a different forecast, backend, or scenario.")
            obs = recording(world, request["recording"], scenario=scenario)
            if obs.action != commands[ids.index(request["id"])]:
                raise ValueError("The recording does not match this command.")
            obs.source_kind, obs.label = "simulator_probe", "Simulated trial " + request["id"]
        elif op == "observe":
            if not isinstance(request.get("recording"), dict):
                raise ValueError("Expected a warehouse track.")
            obs = recording(world, request["recording"], scenario=scenario)
        else:
            obs = recording(world, None, scenario=scenario)

        old = simulate_warehouse_rollout(world, obs.action)
        plan = engine.observe_and_revise(world, obs, ids, commands, goal)
        ckpt_sha = neural_backend.last_checkpoint_sha256 if neural_backend is not None else "NONE"
        cur_digest = _bound_digest(
            world=world, backend=backend, checkpoint_sha256=ckpt_sha,
            scenario=scenario, goal=goal, forecast_digest=plan["ticket"].forecast_digest,
        )
        extra.update(
            inference=plan["inference"],
            changes=plan["diff_summary"],
            observed=obs.to_dict(),
            probe_prior=old["path"],
            recomputed=sum(f.contact_status != "reused_cached_unaffected" for f in plan["forecasts"]),
        )
    elif op == "verify":
        if request["digest"] != cur_digest:
            raise ValueError("The scene, backend, scenario, or forecast changed. Reopen or replan before checking.")
        idx = ids.index(request["id"])
        f = plan["forecasts"][idx]
        ticket = replace(plan["ticket"], action_id=ids[idx], action=commands[idx])
        reference = request.get("reference") is True
        replay_mode = request.get("replay_mode") or ("reference" if reference else "fitted_model")
        if replay_mode not in ("reference", "fitted_model"):
            raise ValueError("Unsupported replay_mode: choose 'reference' or 'fitted_model'")
        if replay_mode == "fitted_model" and backend == "neural":
            raise ValueError(
                "Generic nominal replay cannot validate a neural forecast. Run reference simulation or switch to analytical fit."
            )

        def check(w, action, target):
            results = []
            for hz in (50, 100):
                sim = (
                    reference_run(w, action, dt=1 / hz, scenario=scenario)
                    if replay_mode == "reference"
                    else simulate_warehouse_rollout(w, action, dt=1 / hz)
                )
                fc = replace(
                    f, path=sim["path"], end_pos=sim["end_pos"],
                    hazard_hit=sim["hazard_hit"], obstacle_hit=sim["obstacle_hit"],
                    timestamps=sim["timestamps"],
                )
                score = score_forecast_on_goal(fc, target)
                results.append(dict(
                    hz=hz, passed=score["pred_pass"], distance=score["dist_m"],
                    hazard=fc.hazard_hit, obstacle=fc.obstacle_hit, path=fc.path,
                ))
            return dict(
                verified_pass=all(x["passed"] for x in results),
                rates=results,
                reference=(replay_mode == "reference"),
                replay_mode=replay_mode,
                scenario=scenario,
                backend=backend,
                checkpoint_sha256=ckpt_sha,
                predicted_pass_before_verify=score_forecast_on_goal(f, target)["pred_pass"],
                predicted_dist_m=score_forecast_on_goal(f, target)["dist_m"],
            )

        ver_out = engine.verify_bound(world, ticket, goal, check)
        ver_out["bound_digest"] = cur_digest
        ver_out["verify_ms"] = round((time.perf_counter() - t_req0) * 1000.0, 2)
        return ver_out
    elif op not in ("start", "open", "edit", "replan"):
        raise ValueError("Unknown operation")

    routes = _routes_from_forecasts(plan["forecasts"], goal)
    if backend == "neural" and neural_backend is not None:
        extra["backend_meta"] = {
            "backend": "neural",
            "scenario": scenario,
            "neural_status": neural_backend.last_neural_status,
            "checkpoint_sha256": neural_backend.last_checkpoint_sha256,
            "device": neural_backend.last_device,
            "revision_ms": neural_backend.last_timing_ms,
            "within_family_note": neural_backend.last_within_family_note,
            "invalid_prob_definition": "Estimated probability that nominal trajectory shifts >25 cm or flips barrier/crate contact.",
            "total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
        }
    else:
        extra["backend_meta"] = {
            "backend": "analytical",
            "scenario": scenario,
            "checkpoint_sha256": "NONE",
            "fit_report": fit_report,
            "total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
        }

    # Include compact side-by-side contender summary whenever observations exist or explicitly requested!
    if request.get("include_compare") or (world.observations and op in ("probe", "observe", "use_trial", "replan")):
        extra["contenders"] = _evaluate_contenders(
            world, ids, commands, goal, scenario, simulate_missing_weights=sim_missing
        )

    snapshot = json.dumps(world.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return dict(snapshot=snapshot, routes=routes, digest=cur_digest, goal=goal, **extra)


if __name__ == "__main__":
    try:
        msg = json.loads(sys.stdin.buffer.read().decode("utf8"))
        print(json.dumps(run(msg), separators=(",", ":"), allow_nan=False))
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError, RecursionError) as exc:
        print(json.dumps({"error": str(exc)[:240] or "Invalid warehouse file"}))
