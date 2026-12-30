"""Milestone 4 Foundation: 6-Scene 'Afterimage Learns Your World' Warehouse Engine.

Demonstrates ALL SIX scenes end-to-end on the unified afterimage_core architecture locally:
  Scene 1 (Import)    : Import an unfamiliar multi-object warehouse with uncertain conveyor & floor props.
  Scene 2 (Imagine)   : Compare 256 fixed-duration launches to the loading bay.
  Scene 3 (Surprise)  : Generate a simulated reference recording and compare it with the forecast.
  Scene 4 (Learn)     : Update persistent PhysicalMemoryStore, revise 256 futures, discover a newly
                        emerged FragileCrate collision risk, and replan safely!
  Scene 5 (Intervene) : Double package weight (2->4 kg) + shift SafetyBarrier (+0.45 m in Z), fork a
                        versioned counterfactual branch, and replan & verify a new safe route!
  Scene 6 (Remember)  : Save to .aiworld v2, reload in a brand-new instance, confirm acquired memory
                        persists AND transfers automatically to a newly imported similar warehouse!
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np

from .counterfactual_engine import CounterfactualEngine, score_forecast_on_goal
from .world_model import OperatingMode, TrajectoryForecast, UnifiedWorldModel
from .world_state import (
    EntityState,
    EpistemicValue,
    InterventionSpec,
    ObservationRecord,
    PhysicalMemoryEntry,
    WorldRepresentation,
    load_aiworld_v2,
    save_aiworld_v2,
)


def create_warehouse_world(world_id: str = "wh_alpha_01", title: str = "Unfamiliar Robotic Warehouse") -> WorldRepresentation:
    """Scene 1: Import an unfamiliar multi-object warehouse with highlighted uncertain machinery."""
    entities = [
        EntityState(
            entity_id="pkg_01", name="DeliveryPackage", kind="package", dynamic=True,
            pose=[0.0, 0.20, 0.0, 0.0, 0.0, 0.0], size=[0.40, 0.40, 0.40],
            properties={
                "mass_kg": EpistemicValue(2.0, "known", 0.0, "cad_manifest"),
                "friction": EpistemicValue(0.24, "assumed", 0.12, "material_prior"),
            },
            tags=["cardboard", "payload"],
        ),
        EntityState(
            entity_id="conv_01", name="ConveyorBelt_01", kind="conveyor", dynamic=False,
            pose=[2.6, 0.05, 0.0, 0.0, 0.0, 0.0], size=[3.0, 0.10, 1.50],
            properties={
                "belt_accel_x": EpistemicValue(0.0, "uncertain", 0.85, "uncalibrated_motor"),
                "belt_drift_z": EpistemicValue(0.0, "uncertain", 0.90, "uncalibrated_alignment"),
                "load_sensitivity": EpistemicValue(0.0, "uncertain", 0.70, "uncalibrated_motor"),
            },
            tags=["belt", "roller_conveyor", "heavy_duty"],
            machinery_params={"zone_x": [1.1, 4.1], "zone_z": [-0.75, 0.75]},
        ),
        EntityState(
            entity_id="barrier_01", name="SafetyBarrier", kind="barrier", dynamic=False,
            pose=[3.4, 0.45, -1.05, 0.0, 0.0, 0.0], size=[0.50, 0.90, 0.60],
            properties={"restitution": EpistemicValue(0.35, "assumed", 0.10, "steel_guard")},
            tags=["static_guard"],
        ),
        EntityState(
            entity_id="fragile_01", name="FragileGlassCrate", kind="hazard_zone", dynamic=False,
            pose=[4.5, 0.35, 1.15, 0.0, 0.0, 0.0], size=[0.75, 0.70, 0.75],
            properties={"damage_threshold_m": EpistemicValue(0.0, "known", 0.0, "safety_spec")},
            tags=["fragile", "avoid"],
        ),
        EntityState(
            entity_id="bay_01", name="LoadingBay", kind="loading_bay", dynamic=False,
            pose=[6.2, 0.02, 0.10, 0.0, 0.0, 0.0], size=[1.2, 0.04, 1.2],
            properties={}, tags=["target_zone"],
        ),
    ]
    return WorldRepresentation(world_id=world_id, title=title, domain="warehouse", entities=entities)


def _dist_xz_box(px: float, pz: float, cx: float, cz: float, hx: float, hz: float) -> float:
    return math.hypot(max(0.0, abs(px - cx) - hx), max(0.0, abs(pz - cz) - hz))


def simulate_warehouse_rollout(
    world: WorldRepresentation,
    action: list[float],
    *,
    override_belt_accel_x: float | None = None,
    override_belt_drift_z: float | None = None,
    override_load_sens: float | None = None,
    dt: float = 0.02,
    seconds: float = 2.0,
) -> dict[str, Any]:
    """Deterministic multi-object warehouse package-on-conveyor integrator (supports dual-rate checks)."""
    pkg = world.entities["pkg_01"]
    conv = world.entities["conv_01"]
    barrier = world.entities["barrier_01"]
    fragile = world.entities["fragile_01"]

    mass = float(pkg.properties["mass_kg"].value)
    mu = float(pkg.properties["friction"].value)
    g = float(world.global_properties["gravity"].value)
    pkg_r = max(pkg.size[0], pkg.size[2]) * 0.5

    # Read belt physics from persistent memory / properties unless hidden truth overrides are passed
    b_ax = float(conv.properties["belt_accel_x"].value) if override_belt_accel_x is None else override_belt_accel_x
    b_dz = float(conv.properties["belt_drift_z"].value) if override_belt_drift_z is None else override_belt_drift_z
    b_ls = float(conv.properties["load_sensitivity"].value) if override_load_sens is None else override_load_sens
    zx0, zx1 = conv.machinery_params["zone_x"]
    zz0, zz1 = conv.machinery_params["zone_z"]

    # Command is [impulse_vx, 0.0, impulse_vz] delivered by launcher arm (scaled inversely by sqrt(mass/2))
    scale_m = math.sqrt(2.0 / max(0.5, mass))
    x, y, z = float(pkg.pose[0]), float(pkg.pose[1]), float(pkg.pose[2])
    vx, vz = float(action[0]) * scale_m, float(action[2]) * scale_m

    steps = int(round(seconds / dt))
    stride = max(1, int(round(0.1 / dt)))
    ts = [0.0]
    path = [[round(x, 4), round(y, 4), round(z, 4)]]
    haz_hit = False
    obs_hit = False
    min_haz = 99.0
    min_obs = 99.0
    touched_conveyor = False

    bx, bz = float(barrier.pose[0]), float(barrier.pose[2])
    bhx, bhz = barrier.size[0] * 0.5, barrier.size[2] * 0.5
    fx, fz = float(fragile.pose[0]), float(fragile.pose[2])
    fhx, fhz = fragile.size[0] * 0.5, fragile.size[2] * 0.5

    for k in range(1, steps + 1):
        in_conv = (zx0 <= x <= zx1) and (zz0 <= z <= zz1)
        if in_conv:
            touched_conveyor = True
            # Load-dependent belt acceleration & lateral drift!
            load_factor = 1.0 + b_ls * (mass - 2.0) / 2.0
            vx += (b_ax * load_factor) * dt
            vz += (b_dz * load_factor) * dt

        spd = math.hypot(vx, vz)
        if spd > 1e-4:
            decel = mu * g * dt
            nxt = max(0.0, spd - decel)
            vx *= nxt / spd
            vz *= nxt / spd

        x += vx * dt
        z += vz * dt

        d_obs = _dist_xz_box(x, z, bx, bz, bhx, bhz) - pkg_r
        if d_obs < min_obs:
            min_obs = d_obs
        if d_obs <= 0.0:
            obs_hit = True
            # Simple inelastic bounce stop on barrier
            vx *= -0.25
            vz *= -0.25

        d_haz = _dist_xz_box(x, z, fx, fz, fhx, fhz) - pkg_r
        if d_haz < min_haz:
            min_haz = d_haz
        if d_haz <= 0.0:
            haz_hit = True

        if k % stride == 0 or k == steps:
            ts.append(round(k * dt, 4))
            path.append([round(x, 4), round(y, 4), round(z, 4)])

    return {
        "timestamps": ts,
        "path": path,
        "end_pos": path[-1],
        "hazard_hit": haz_hit,
        "obstacle_hit": obs_hit,
        "min_hazard_clearance_m": round(min_haz, 4),
        "min_obstacle_clearance_m": round(min_obs, 4),
        "touched_conveyor": touched_conveyor,
    }


class WarehousePhysicsBackend:
    mode = OperatingMode.PHYSICS_DOMINANT

    def forecast_batch(self, world: WorldRepresentation, action_ids: list[str], actions: list[list[float]], *, cached_nominal=None) -> list[TrajectoryForecast]:
        out = []
        for aid, act in zip(action_ids, actions):
            r = simulate_warehouse_rollout(world, act)
            out.append(TrajectoryForecast(
                action_id=aid, action=list(act), timestamps=r["timestamps"], path=r["path"], end_pos=r["end_pos"],
                hazard_hit=r["hazard_hit"], obstacle_hit=r["obstacle_hit"],
                min_hazard_clearance_m=r["min_hazard_clearance_m"], min_obstacle_clearance_m=r["min_obstacle_clearance_m"],
                contact_status="simulated_nominal", uncertainty_m=0.08, invalid_prob=0.0, touched_conveyor=r["touched_conveyor"],
                mode_used=self.mode.value, source_revision=world.revision,
            ))
        return out


class WarehouseHybridRevisionBackend:
    """Selectively revises ONLY cached futures intersecting the conveyor zone when conveyor memory updates!"""

    mode = OperatingMode.HYBRID_REVISION

    def forecast_batch(
        self,
        world: WorldRepresentation,
        action_ids: list[str],
        actions: list[list[float]],
        *,
        cached_nominal: list[TrajectoryForecast] | None = None,
    ) -> list[TrajectoryForecast]:
        has_conv_mem = len(world.physical_memory.for_entity("conv_01")) > 0
        out = []
        for idx, (aid, act) in enumerate(zip(action_ids, actions)):
            # Selective reuse: if cached nominal never enters the conveyor zone & same geometry, reuse directly!
            if cached_nominal is not None and has_conv_mem:
                cf = cached_nominal[idx]
                if cf.touched_conveyor is False and cf.action == act and cf.action_id == aid:
                    reused = copy.deepcopy(cf)
                    reused.source_revision = world.revision
                    reused.mode_used = self.mode.value
                    reused.contact_status = "reused_cached_unaffected"
                    # Preserve the same scoring inputs as a cold forecast in this mode.
                    reused.uncertainty_m = 0.04
                    reused.invalid_prob = 0.10
                    out.append(reused)
                    continue
            r = simulate_warehouse_rollout(world, act)
            out.append(TrajectoryForecast(
                action_id=aid, action=list(act), timestamps=r["timestamps"], path=r["path"], end_pos=r["end_pos"],
                hazard_hit=r["hazard_hit"], obstacle_hit=r["obstacle_hit"],
                min_hazard_clearance_m=r["min_hazard_clearance_m"], min_obstacle_clearance_m=r["min_obstacle_clearance_m"],
                contact_status="revised_from_persistent_memory", uncertainty_m=0.04, invalid_prob=0.10, touched_conveyor=r["touched_conveyor"],
                mode_used=self.mode.value, source_revision=world.revision,
            ))
        return out


def infer_warehouse_conveyor_from_recording(
    world: WorldRepresentation,
    obs: ObservationRecord,
    cached_nominal: list[TrajectoryForecast],
) -> dict[str, Any]:
    """Scene 3 -> 4: Localize discrepancy to ConveyorBelt_01, fit load-drift parameters, & persist memory."""
    nom = simulate_warehouse_rollout(world, obs.action)
    p_obs = np.asarray(obs.actor_path, dtype=np.float64)
    p_nom = np.asarray(nom["path"], dtype=np.float64)
    end_err = float(np.linalg.norm(p_obs[-1] - p_nom[-1]))
    if end_err <= 0.05:
        return {"surprise_detected": False, "end_error_m": round(end_err, 4), "localized_entity_id": None, "memory_entries_added": []}

    if not nom["touched_conveyor"]:
        raise ValueError("The probe missed the belt. Its motion cannot identify belt drift.")
    # Estimate the effective acceleration at this mass. One run cannot identify
    # both the base drive and how the drive responds to a change of mass.
    mass = float(world.entities["pkg_01"].properties["mass_kg"].value)
    load = world.entities["conv_01"].properties["load_sensitivity"]
    gain = 1.0 + float(load.value) * (mass - 2.0) / 2.0
    if gain < 0.05:
        raise ValueError("Load assumption makes the belt drive unidentifiable.")
    if len(obs.timestamps) != len(p_obs) or len(p_obs) < 3 or np.any(np.diff(obs.timestamps) <= 0):
        raise ValueError("A recording needs ordered time samples.")
    def loss_for(ax, dz):
        sim = simulate_warehouse_rollout(world, obs.action, override_belt_accel_x=float(ax), override_belt_drift_z=float(dz))
        sampled = np.column_stack([np.interp(obs.timestamps, sim["timestamps"], col) for col in np.asarray(sim["path"]).T])
        return float(np.sqrt(np.mean(np.sum((sampled - p_obs) ** 2, axis=1))))
    best_loss = 1e9
    best_ax, best_dz = 0.0, 0.0
    for ax in np.linspace(-1.5, 2.5, 17):
        for dz in np.linspace(-2.5, 3.0, 23):
            loss = loss_for(ax, dz)
            if loss < best_loss:
                best_loss, best_ax, best_dz = loss, float(ax), float(dz)
    # Fine polish
    for ax in np.linspace(best_ax - 0.25, best_ax + 0.25, 11):
        for dz in np.linspace(best_dz - 0.25, best_dz + 0.25, 11):
            loss = loss_for(ax, dz)
            if loss < best_loss:
                best_loss, best_ax, best_dz = loss, float(ax), float(dz)

    conv = world.entities["conv_01"]
    prior = loss_for(conv.properties["belt_accel_x"].value, conv.properties["belt_drift_z"].value)
    if best_loss > 0.12 or best_loss >= 0.8 * prior:
        raise ValueError("Belt drift alone cannot explain this recording. The prior forecast is unchanged.")
    # Two loads give two effective acceleration vectors. Fit the shared scalar
    # load response only when both axes agree with a common change in gain.
    params = {}
    evidence = [obs.obs_id]
    effective = np.array([best_ax, best_dz]) * gain
    previous = world.physical_memory.entries.get("mem_conv_01_load_drift")
    if previous and previous.mechanism_signature == "belt_at_mass_v2":
        x0, z0, m0 = previous.latent_context
        if abs(mass - m0) >= 0.5:
            slope = 2 * (effective - [x0, z0]) / (mass - m0)
            intercept = effective - slope * (mass - 2) / 2
            sensitivity = float(intercept @ slope / max(1e-8, intercept @ intercept))
            if (np.linalg.norm(intercept) < 0.1 or np.linalg.norm(slope - sensitivity * intercept) > 0.16
                    or not -0.4 <= sensitivity <= 1.0):
                raise ValueError("The two probes disagree with a shared belt response. Check mass, friction and recording alignment.")
            best_ax, best_dz = map(float, intercept)
            evidence = previous.evidence_obs_ids[-1:] + evidence
            params["load_sensitivity"] = round(sensitivity, 4)
            conv.properties["load_sensitivity"] = EpistemicValue(
                params["load_sensitivity"], "inferred", 0.12, "obs:" + ",".join(evidence), world.revision)
    conv.properties["belt_accel_x"] = EpistemicValue(round(best_ax, 3), "inferred", round(max(0.03, best_loss), 4), f"obs:{obs.obs_id}", world.revision)
    conv.properties["belt_drift_z"] = EpistemicValue(round(best_dz, 3), "inferred", round(max(0.03, best_loss), 4), f"obs:{obs.obs_id}", world.revision)

    mem = PhysicalMemoryEntry(
        memory_id="mem_conv_01_load_drift",
        entity_id="conv_01",
        entity_kind="conveyor",
        tags=list(conv.tags),
        mechanism_signature="belt_at_mass_v2",
        inferred_params={"belt_accel_x": round(best_ax, 3), "belt_drift_z": round(best_dz, 3), **params},
        latent_context=[float(effective[0]), float(effective[1]), mass],
        confidence=round(max(0.65, 1.0 - best_loss * 2.0), 4),
        evidence_obs_ids=evidence,
        learned_at_revision=world.revision,
    )
    world.physical_memory.upsert(mem)
    world.refresh_revision()
    return {
        "surprise_detected": True,
        "end_error_m": round(end_err, 4),
        "fit_path_rms_m": round(best_loss, 4),
        "localized_entity_id": "conv_01",
        "inferred_params": mem.inferred_params,
        "memory_entries_added": [mem.memory_id],
    }


def make_warehouse_action_bank(n: int = 256) -> tuple[list[str], list[list[float]]]:
    """Public 256-action launcher bank spanning straight, upper-flank, lower-flank, and heavy-payload routes."""
    ids, acts = [], []
    vxs = np.linspace(4.2, 9.6, 16)
    vzs = np.linspace(-3.6, 2.0, 16)
    idx = 0
    for vx in vxs:
        for vz in vzs:
            ids.append(f"WH{idx:03d}")
            acts.append([round(float(vx), 3), 0.0, round(float(vz), 3)])
            idx += 1
    assert len(acts) == n
    return ids, acts


def run_six_scene_warehouse_demo(save_path: Path) -> dict[str, Any]:
    """Execute ALL 6 scenes of 'Afterimage Learns Your World' locally and return full verified audit."""
    # Hidden true conveyor behavior (NEVER exposed to planner; only generates the Scene 3 recording & truth check!)
    TRUE_AX, TRUE_DZ, TRUE_LS = 1.15, 1.85, 0.35

    def hidden_truth_verifier(w: WorldRepresentation, act: list[float], goal: dict[str, Any]) -> dict[str, Any]:
        # Dual-rate check at dt=0.02 (50 Hz) and dt=0.01 (100 Hz)
        r1 = simulate_warehouse_rollout(w, act, override_belt_accel_x=TRUE_AX, override_belt_drift_z=TRUE_DZ, override_load_sens=TRUE_LS, dt=0.02)
        r2 = simulate_warehouse_rollout(w, act, override_belt_accel_x=TRUE_AX, override_belt_drift_z=TRUE_DZ, override_load_sens=TRUE_LS, dt=0.01)
        f1 = TrajectoryForecast("v", act, r1["timestamps"], r1["path"], r1["end_pos"], r1["hazard_hit"], r1["obstacle_hit"], r1["min_hazard_clearance_m"], r1["min_obstacle_clearance_m"], "truth", 0.0, 0.0, "truth", w.revision)
        f2 = TrajectoryForecast("v", act, r2["timestamps"], r2["path"], r2["end_pos"], r2["hazard_hit"], r2["obstacle_hit"], r2["min_hazard_clearance_m"], r2["min_obstacle_clearance_m"], "truth", 0.0, 0.0, "truth", w.revision)
        s1 = score_forecast_on_goal(f1, goal)
        s2 = score_forecast_on_goal(f2, goal)
        return {
            "verified_pass": bool(s1["pred_pass"] and s2["pred_pass"]),
            "rate1_pass": s1["pred_pass"],
            "rate2_pass": s2["pred_pass"],
            "true_dist_m": s1["dist_m"],
            "true_hazard_hit": r1["hazard_hit"],
            "true_obstacle_hit": r1["obstacle_hit"],
        }

    wm = UnifiedWorldModel(
        physics_backend=WarehousePhysicsBackend(),
        hybrid_backend=WarehouseHybridRevisionBackend(),
        inference_fn=infer_warehouse_conveyor_from_recording,
    )
    engine = CounterfactualEngine(wm)
    action_ids, actions = make_warehouse_action_bank(256)
    goal = {"name": "LoadingBayFastSafe", "target_xz": [6.2, 0.10], "radius_m": 0.65, "avoid_hazard": True, "avoid_obstacle": True}

    # --- SCENE 1: IMPORT ---
    world = create_warehouse_world()
    scene1 = {"world_id": world.world_id, "revision": world.revision, "uncertain_highlights": world.uncertain_highlights()}

    # --- SCENE 2: IMAGINE (256 futures) ---
    s2 = engine.imagine(world, action_ids, actions, goal)
    # Check what would ACTUALLY happen if we ran the nominal recommendation on the true warehouse!
    s2_truth_audit = hidden_truth_verifier(world, s2["ticket"].action, goal)

    # --- SCENE 3 & 4: SURPRISE + LEARN (observe recording, revise 256 futures, discover risk, replan!) ---
    probe_action = [5.4, 0.0, 0.10]
    true_clip = simulate_warehouse_rollout(world, probe_action, override_belt_accel_x=TRUE_AX, override_belt_drift_z=TRUE_DZ, override_load_sens=TRUE_LS)
    obs_rec = ObservationRecord(
        obs_id="rec_conveyor_load_01", label="Conveyor Under Load Recording",
        action=probe_action, timestamps=true_clip["timestamps"], actor_path=true_clip["path"], end_pos=true_clip["end_pos"],
        source_kind="simulator_probe",
    )
    s4 = engine.observe_and_revise(world, obs_rec, action_ids, actions, goal)
    s4_ver = engine.verify_bound(world, s4["ticket"], goal, hidden_truth_verifier)

    # --- SCENE 5: INTERVENE (double package weight 2->4 kg + shift barrier +0.45 m X, +0.25 m Z!) ---
    interv = InterventionSpec(
        intervention_id="int_heavy_pkg_shift_barrier",
        description="Double package mass (2.0 -> 4.0 kg) and shift SafetyBarrier (+0.45 m X, +0.25 m Z)",
        entity_edits=[
            {"entity_id": "pkg_01", "set_properties": {"mass_kg": 4.0}},
            {"entity_id": "barrier_01", "pose_delta": [0.45, 0.0, 0.25, 0.0, 0.0, 0.0]},
        ],
    )
    forked_world, s5 = engine.intervene_and_replan(world, interv, "branch_heavy_barrier", "Double Mass + Shifted Barrier", action_ids, actions, goal)
    before_heavy_probe = engine.verify_bound(forked_world, s5["ticket"], goal, hidden_truth_verifier)
    heavy = simulate_warehouse_rollout(forked_world, probe_action, override_belt_accel_x=TRUE_AX,
                                       override_belt_drift_z=TRUE_DZ, override_load_sens=TRUE_LS)
    heavy_obs = ObservationRecord("heavy_probe", "Second load", probe_action, heavy["timestamps"],
                                  heavy["path"], heavy["end_pos"], source_kind="simulator_probe")
    s5 = engine.observe_and_revise(forked_world, heavy_obs, action_ids, actions, goal)
    s5_ver = engine.verify_bound(forked_world, s5["ticket"], goal, hidden_truth_verifier)

    # --- SCENE 6: REMEMBER (save .aiworld v2, reload fresh, AND transfer memory to a new warehouse!) ---
    save_aiworld_v2(forked_world, save_path)
    reloaded = load_aiworld_v2(save_path)
    s6_reloaded = engine.imagine(reloaded, action_ids, actions, goal)
    s6_ver = engine.verify_bound(reloaded, s6_reloaded["ticket"], goal, hidden_truth_verifier)

    # Transfer acquired conveyor memory to a brand-new imported warehouse (wh_beta_02) WITHOUT re-recording!
    new_warehouse = create_warehouse_world(world_id="wh_beta_02", title="Newly Imported Sister Warehouse")
    transferred_ids = new_warehouse.transfer_memory_from(reloaded)
    s6_xfer = engine.imagine(new_warehouse, action_ids, actions, goal)
    s6_xfer_ver = engine.verify_bound(new_warehouse, s6_xfer["ticket"], goal, hidden_truth_verifier)

    return {
        "scene1_import": scene1,
        "scene2_imagine": {
            "mode_used": s2["mode_used"], "n_futures": s2["n_futures"],
            "recommended_id": s2["recommended_action_id"], "nominal_pred_pass": s2["recommended_score"]["pred_pass"],
            "hidden_truth_if_executed_unlearned": s2_truth_audit,
        },
        "scene3_4_surprise_and_learn": {
            "mode_used": s4["mode_used"],
            "inference": s4["inference"],
            "diff_summary": s4["diff_summary"],
            "new_recommended_id": s4["recommended_action_id"],
            "verified_after_learning": s4_ver["verified_pass"],
        },
        "scene5_intervene": {
            "before_second_load_probe": before_heavy_probe,
            "second_load_inference": s5["inference"],
            "branch_id": forked_world.active_branch_id,
            "world_revision": forked_world.revision,
            "recommended_id": s5["recommended_action_id"],
            "verified_after_intervention": s5_ver["verified_pass"],
        },
        "scene6_remember": {
            "saved_path": str(save_path),
            "reloaded_revision_matches": reloaded.revision == forked_world.revision,
            "reloaded_memory_count": len(reloaded.physical_memory.entries),
            "reloaded_verified_pass": s6_ver["verified_pass"],
            "transferred_memory_ids": transferred_ids,
            "sister_warehouse_verified_pass_zero_new_recordings": s6_xfer_ver["verified_pass"],
        },
    }
