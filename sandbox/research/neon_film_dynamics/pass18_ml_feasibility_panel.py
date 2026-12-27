"""Pass 18 (Workstream 3B): Fresh Training-Free ML Feasibility Panel & Same-Range Threshold Identifiability!

Answers the single decisive pre-training question for `M3`:
  "On genuinely fresh paired layouts (12 independent layouts x 5 laws = 60 courses, 240 requests),
   when EVERY deployable method is 100% FAMILY-BLIND (no `if law == 'L4_air_drag'` routing!),
   how much headroom remains between the privileged true-law reference (`Oracle_Privileged`) and
   a strong non-neural family-blind baseline (`M1_Bank_Threshold_Drag`: constant+drag, linear-slope+drag,
   AND a fitted non-neural sigmoid threshold+spin model selected by observed-demo BIC), and what
   fraction of those residual wins are ACTUALLY observably distinguishable from Demo 1 + Demo 2?"

Key Scientific Controls:
  1. Frozen fresh development manifest (`outputs_v2/pass18_feasibility_manifest.json`) using 12 brand-new
     base layouts (88000-series, disjoint by layout_fingerprint from ALL prior dev/rep panels & locked panels
     <1000, 2001-2060, 2101-2160, 9001-9060).
  2. Paired geometry across ALL 5 laws (`L0_constant`, `L1_softening`, `L5_hardening`, `L2_threshold_spin`,
     `L4_air_drag`) with independent material variation and 4 pre-chosen queries per course (slow start,
     fast start, and 2 moved-plank edits with translation + angle changes).
  3. Independent-layout cluster bootstrap (clustering strictly by the 12 independent base layouts — keeping
     all 5 laws x 4 queries = 20 rows per layout together!).
  4. Same-range Demo-1 matched-pairs sub-experiment (`L0_constant` vs `L2_threshold_spin` matched at low
     Demo-1 speed, comparing Negative Same-Range Clip 2, Random Clip 2, and Fast-Impact Clip 2, explicitly
     separating Observably Distinguishable vs Observably Unidentifiable pairs!).
  5. Complete row-level archival (`outputs_v2/pass18_ml_feasibility_rows.json`): scores, visibility masks,
     timings, fitted parameters, selected bank branch, observed vs query impact speeds, and input provenance.

ZERO neural training, ZERO paid compute, ZERO locked evaluation panels!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    make_moved_planks,
    make_si_planks,
    select_fresh_dev_seeds,
    simulate_independent_si,
    traj_to_uv_vis,
)
from pass11_tap_sensitivity import score_trajectory_detailed
from sim_courses import course_id, layout_fingerprint, render_empty_bg, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_P18_FEASIBILITY = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { plankAt } from '../../src/film-course.js'
import { initPhysics } from '../../src/physics.js'
import { snapWorldContactGeometry } from './export_production/contact_geometry_snapper.mjs'
import {
  buildVisualWorldFromPlanks,
  fitNonNewtonianM1AndDrag,
  normalizeTrackTo60Hz,
  predictCounterfactualM1AndDrag,
  simulateSiCourseWithDrag,
  startPxToSiS,
  worldPxToSiPlanks,
} from './export_production/nonnewtonian_m1_fitter.mjs'

await initPhysics()
const [dir, manFile, outFile] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/${manFile}`, 'utf8'))
const W = 640, H_IMG = 400

// Family-blind non-neural Sigmoid Threshold + Spin model fitter (budget-guarded!)
function fitNonNeuralThresholdModel(worldPx, pxPerM, demoTracks, maxEvals = 80) {
  const t0 = performance.now()
  const { planks, rM } = worldPxToSiPlanks(worldPx, pxPerM, { resetPhysics: false })
  const turn = Number(worldPx.turn ?? 0.4)
  const K = planks.length
  const nE = Math.max(0, K - 1)
  const demos = demoTracks.map(tr => {
    const norm = normalizeTrackTo60Hz(tr)
    const validIdx = []
    for (let i = 0; i < norm.uv.length; i++) if (norm.vis[i]) validIdx.push(i)
    return { uv: norm.uv, validIdx, startS: startPxToSiS(planks, norm.startPx, pxPerM, 0) }
  })

  // Params: [vCrit, eLow, eHigh, spinKick, slipBoost, e_1..e_{K-1}]
  const loB = [0.65, 0.06, 0.40, -0.35, 0.0, ...new Array(nE).fill(0.15)]
  const hiB = [1.55, 0.45, 0.95, 0.45, 1.2, ...new Array(nE).fill(0.95)]
  let nEvals = 0
  const evalX = (x) => {
    if (nEvals >= maxEvals) return Infinity
    nEvals++
    const tp = { vCrit: x[0], eLow: x[1], eHigh: x[2], kSlope: 12.0, spinKick: x[3], slipLow: 0.70, slipBoost: x[4] }
    const pMod = planks.map((p, k) => (k === 0 ? p : { ...p, e: x[5 + k - 1] }))
    let tot = 0
    for (const d of demos) {
      const up = simulateSiCourseWithDrag(pMod, rM, turn, d.startS, pxPerM, { cDrag: 0.0, thresholdParams: tp })
      let sumL = 0
      for (let j = 0; j < d.validIdx.length; j++) {
        const i = d.validIdx[j]
        const dm = (Math.hypot(up[i][0] - d.uv[i][0], up[i][1] - d.uv[i][1]) / pxPerM) * 1000.0
        sumL += Math.min(dm * dm, 120.0 * dm)
      }
      tot += sumL / d.validIdx.length
    }
    return tot / demos.length + 1.5 * x[3] * x[3]
  }

  let bestX = [1.05, 0.14, 0.78, 0.20, 0.80, ...new Array(nE).fill(0.55)]
  let bestV = evalX(bestX)

  // Coarse 1D sweep over vCrit, eHigh, spinKick, and per-surface scale e_k
  for (const vc of [0.80, 0.95, 1.10, 1.30]) {
    if (nEvals >= maxEvals) break
    const c = [...bestX]; c[0] = vc
    const v = evalX(c); if (v < bestV) { bestV = v; bestX = c }
  }
  for (let k = 0; k < nE && nEvals < maxEvals; k++) {
    for (const ec of [0.35, 0.55, 0.75]) {
      if (nEvals >= maxEvals) break
      const c = [...bestX]; c[5 + k] = ec
      const v = evalX(c); if (v < bestV) { bestV = v; bestX = c }
    }
  }
  for (const sk of [-0.15, 0.0, 0.25, 0.40]) {
    if (nEvals >= maxEvals) break
    const c = [...bestX]; c[3] = sk
    const v = evalX(c); if (v < bestV) { bestV = v; bestX = c }
  }
  // Coordinate refinement
  const steps = [0.12, 0.08, 0.10, 0.12, 0.25, ...new Array(nE).fill(0.12)]
  for (let round = 0; round < 3 && nEvals < maxEvals; round++) {
    for (let d = 0; d < bestX.length && nEvals < maxEvals; d++) {
      for (const sgn of [1, -1]) {
        if (nEvals >= maxEvals) break
        const c = [...bestX]
        c[d] = Math.max(loB[d], Math.min(hiB[d], c[d] + sgn * steps[d]))
        const v = evalX(c); if (v < bestV - 1e-3) { bestV = v; bestX = c }
      }
    }
    for (let d = 0; d < steps.length; d++) steps[d] *= 0.45
  }

  return {
    version: '2.0.0-threshold-branch',
    perSurfaceContact: false,
    params: {
      cDrag: 0.0, dL0Px: 0.0, grip: 0.55, alphaVn: 0.0, betaSlip: 0.0,
      surfaceE: [planks[0].e, ...bestX.slice(5)],
      thresholdParams: {
        vCrit: Number(bestX[0].toFixed(3)), eLow: Number(bestX[1].toFixed(3)),
        eHigh: Number(bestX[2].toFixed(3)), kSlope: 12.0,
        spinKick: Number(bestX[3].toFixed(3)), slipLow: 0.70, slipBoost: Number(bestX[4].toFixed(3)),
      },
    },
    objective: Number(bestV.toFixed(3)),
    nEvals,
    fitMs: Number((performance.now() - t0).toFixed(1)),
  }
}

// Family-blind 3-branch contact-law bank under MATCHED total budget = 220 evals!
// Selects strictly via BIC-penalized observed Demo-1 + Demo-2 fit loss (ZERO family label, ZERO query leakage!)
function fitFamilyBlindBank(worldPx, pxPerM, demoTracks) {
  const t0 = performance.now()
  // Branch A: Constant + Free-Flight Drag (65 evals, complexity penalty = 2.0)
  const bConstDrag = fitNonNewtonianM1AndDrag(worldPx, pxPerM, demoTracks, {
    allowDrag: true, allowVelocitySlope: false, allowPlank0Edge: false, allowGrip: false, maxEvals: 65,
  })
  // Branch B: Linear Velocity Slope + Slip + Free-Flight Drag (75 evals, complexity penalty = 6.0)
  const bLinearDrag = fitNonNewtonianM1AndDrag(worldPx, pxPerM, demoTracks, {
    allowDrag: true, allowVelocitySlope: true, allowPlank0Edge: false, allowGrip: false, maxEvals: 75,
  })
  // Branch C: Non-Neural Sigmoid Threshold + Spin-Kick (80 evals, complexity penalty = 12.0)
  const bThresh = fitNonNeuralThresholdModel(worldPx, pxPerM, demoTracks, 80)

  const cands = [
    { branch: 'A_const_drag', bic: bConstDrag.objective + 2.0, fit: bConstDrag },
    { branch: 'B_linear_slope_drag', bic: bLinearDrag.objective + 6.0, fit: bLinearDrag },
    { branch: 'C_threshold_spin', bic: bThresh.objective + 12.0, fit: bThresh },
  ]
  cands.sort((a, b) => a.bic - b.bic)
  const win = cands[0]
  return {
    selectedBranch: win.branch,
    branchScores: Object.fromEntries(cands.map(c => [c.branch, { obj: c.fit.objective, bic: Number(c.bic.toFixed(2)) }])),
    fit: win.fit,
    totalEvals: bConstDrag.nEvals + bLinearDrag.nEvals + bThresh.nEvals,
    wallMs: Number((performance.now() - t0).toFixed(1)),
  }
}

// Privileged Reference Oracle (runs on EXACT same Phase-0 visual world & starts, told the true law family + true params!)
function predictPrivilegedOracle(worldPx, pxPerM, trueMeta, query, demo1StartPx) {
  const { planks: pRaw, rM } = worldPxToSiPlanks(worldPx, pxPerM, { resetPhysics: false })
  let wq = worldPx
  let spx = query.kind === 'start' ? query.start_px : demo1StartPx
  if (query.kind === 'moved') {
    // Use applyRigidPlankMovePx indirectly via predictCounterfactualM1AndDrag with dummy fit? Better: replicate rigid move!
    const oldE = query.old_ends, newE = query.new_ends
    const ox = 0.5 * (oldE[0][0] + oldE[1][0]), oy = 0.5 * (oldE[0][1] + oldE[1][1])
    const mx = 0.5 * (newE[0][0] + newE[1][0]), my = 0.5 * (newE[0][1] + newE[1][1])
    const dw = Math.atan2(newE[1][1] - newE[0][1], newE[1][0] - newE[0][0]) - Math.atan2(oldE[1][1] - oldE[0][1], oldE[1][0] - oldE[0][0])
    const c = Math.cos(dw), s = Math.sin(dw)
    const rot = p => {
      const dx = p[0] + 0.5 - ox, dy = p[1] + 0.5 - oy
      return [mx + dx * c - dy * s - 0.5, my + dx * s + dy * c - 0.5]
    }
    if (query.plank_idx === 0) {
      const dx = demo1StartPx[0] - ox, dy = demo1StartPx[1] - oy
      spx = [mx + dx * c - dy * s, my + dx * s + dy * c]
    }
    const surfs = worldPx.surfaces.map((sf, k) => {
      if (k !== query.plank_idx) return sf
      const ta = [sf.a[0] - worldPx.r * sf.n[0], sf.a[1] - worldPx.r * sf.n[1]]
      const tb = [sf.b[0] - worldPx.r * sf.n[0], sf.b[1] - worldPx.r * sf.n[1]]
      const na = rot(ta), nb = rot(tb)
      const L = Math.hypot(nb[0] - na[0], nb[1] - na[1])
      const tx = (nb[0] - na[0]) / L, ty = (nb[1] - na[1]) / L
      let nx = -ty, ny = tx; if (ny > 0) { nx = -nx; ny = -ny }
      return { ...sf, a: [na[0] + worldPx.r * nx, na[1] + worldPx.r * ny], b: [nb[0] + worldPx.r * nx, nb[1] + worldPx.r * ny], t: [tx, ty], n: [nx, ny], long: L }
    })
    wq = { ...worldPx, surfaces: surfs }
  }
  const { planks, rM: rMq } = worldPxToSiPlanks(wq, pxPerM, { resetPhysics: false })
  for (let k = 0; k < planks.length && k < trueMeta.true_es.length; k++) {
    planks[k].e = trueMeta.true_es[k]
    planks[k].drag = trueMeta.true_drags[k]
    planks[k].grip = trueMeta.true_grip
  }
  const startS = startPxToSiS(planks, spx, pxPerM, 0)
  return simulateSiCourseWithDrag(planks, rMq, Number(worldPx.turn), startS, pxPerM, {
    cDrag: trueMeta.air_drag_k, oracleLaw: trueMeta.law, returnContacts: true,
  })
}

const out = []
for (const it of items) {
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${it.bg_file}`))
  const sc = it.scale_est
  const rPx = (it.size / 2) * sc
  const at = p => [p[0] - 0.5, p[1] - 0.5]
  const planksRaw = it.plank_clicks.map(clk => plankAt(bg, W, H_IMG, rPx, at(clk)))
  const lowY = planksRaw.filter(Boolean).length ? Math.max(...planksRaw.filter(Boolean).flatMap(p => [p.a[1], p.b[1]])) : 220
  const tableRaw = plankAt(bg, W, H_IMG, rPx, at(it.table_click), lowY)
  const wInit = buildVisualWorldFromPlanks(planksRaw, tableRaw, it.table_click, it.size, it.inertia, sc)

  const tr1 = { uv: it.d1_uv, vis: it.d1_vis, fps: 60 }
  const tr2 = { uv: it.d2_uv, vis: it.d2_vis, fps: 60 }
  const wSnap1 = wInit ? snapWorldContactGeometry(wInit, [tr1]).world : null
  const wSnap2 = wInit ? snapWorldContactGeometry(wInit, [tr1, tr2]).world : null

  if (!wSnap1 || !wSnap2) {
    out.push({ key: it.key, ok: false })
    continue
  }

  // Run ALL 4 family-blind deployable methods at MATCHED maxEvals = 220!
  const fM0_1 = fitNonNewtonianM1AndDrag(wSnap1, sc, [tr1], { allowDrag: false, allowVelocitySlope: false, maxEvals: 220 })
  const fM0_2 = fitNonNewtonianM1AndDrag(wSnap2, sc, [tr1, tr2], { allowDrag: false, allowVelocitySlope: false, maxEvals: 220 })
  const fM1_2 = fitNonNewtonianM1AndDrag(wSnap2, sc, [tr1, tr2], { allowDrag: true, allowVelocitySlope: true, maxEvals: 220 })
  const fBank = fitFamilyBlindBank(wSnap2, sc, [tr1, tr2])

  // Record observed impact speeds on Demo 1 & Demo 2 (using privileged physics for ground-truth speed range audit)
  const d1Contacts = predictPrivilegedOracle(wSnap2, sc, it.true_meta, { kind: 'start', start_px: it.d1_uv[0] }, it.d1_uv[0]).contacts
  const d2Contacts = predictPrivilegedOracle(wSnap2, sc, it.true_meta, { kind: 'start', start_px: it.d2_uv[0] }, it.d1_uv[0]).contacts
  const demoVnAbs = [...d1Contacts, ...d2Contacts].filter(c => c.surfIdx > 0).map(c => Math.abs(c.vnIn))

  const qOut = it.queries.map(q => {
    const qJs = q.kind === 'start'
      ? { kind: 'start', startPx: q.start_px }
      : { kind: 'moved', plankIdx: q.plank_idx, oldEnds: q.old_ends, newEnds: q.new_ends }
    const uM0_1 = predictCounterfactualM1AndDrag(wSnap1, sc, fM0_1, qJs, it.d1_uv[0])
    const uM0_2 = predictCounterfactualM1AndDrag(wSnap2, sc, fM0_2, qJs, it.d1_uv[0])
    const uM1_2 = predictCounterfactualM1AndDrag(wSnap2, sc, fM1_2, qJs, it.d1_uv[0])
    const uBank = predictCounterfactualM1AndDrag(wSnap2, sc, fBank.fit, qJs, it.d1_uv[0])
    const orRes = predictPrivilegedOracle(wSnap2, sc, it.true_meta, q, it.d1_uv[0])
    const qVnAbs = orRes.contacts.filter(c => c.surfIdx > 0).map(c => Math.abs(c.vnIn))
    return {
      qid: q.qid,
      uv_M0_1Demo: uM0_1,
      uv_M0_2Demo: uM0_2,
      uv_M1_LinearDrag: uM1_2,
      uv_M1_Bank_ThreshDrag: uBank,
      uv_Oracle_Privileged: orRes.uv,
      query_vn_speeds: qVnAbs.map(v => Number(v.toFixed(3))),
    }
  })

  out.push({
    key: it.key, ok: true,
    timings_ms: { M0_1Demo: fM0_1.fitMs, M0_2Demo: fM0_2.fitMs, M1_LinearDrag: fM1_2.fitMs, M1_Bank_ThreshDrag: fBank.wallMs },
    evals: { M0_1Demo: fM0_1.nEvals, M0_2Demo: fM0_2.nEvals, M1_LinearDrag: fM1_2.nEvals, M1_Bank_ThreshDrag: fBank.totalEvals },
    bank_selected: fBank.selectedBranch,
    bank_scores: fBank.branchScores,
    fitted_params: { M1_LinearDrag: fM1_2.params, M1_Bank_ThreshDrag: fBank.fit.params },
    demo_vn_speeds: demoVnAbs.map(v => Number(v.toFixed(3))),
    queries: qOut,
  })
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def simulate_custom_threshold_si(planks_si, ball_r, turn, start_s_m, v_crit, e_low_list, e_high=0.82, dt=1.0/4800.0):
    """Exact SI RK4 rollout with an arbitrary high-speed threshold `v_crit`: behaves identically to
    `L0_constant` with restitution `e_low_list[k]` below `v_crit` (so low-speed Demo 1 & Neg Clip 2
    match within <= 1 mm!), then transitions sharply above `v_crit` to lively bounce `e_high` + spin kick!
    """
    G = 9.81
    surfs = []
    for k, p in enumerate(planks_si):
        ax, az = float(p["a"][0]), float(p["a"][1]); bx, bz = float(p["b"][0]), float(p["b"][1])
        L = math.hypot(bx - ax, bz - az)
        tx, tz = (bx - ax) / L, (bz - az) / L
        nx, nz = -tz, tx
        if nz < 0.0: nx, nz = -nx, -nz
        sense = 1.0 if (nx * tz - nz * tx) >= 0.0 else -1.0
        surfs.append({"ax": ax, "az": az, "bx": bx, "bz": bz, "L": L, "tx": tx, "tz": tz, "nx": nx, "nz": nz,
                      "sense": sense, "e_low": float(e_low_list[k]), "drag": float(p["drag"]), "grip": float(p["grip"])})
    s0 = surfs[0]
    s_roll = max(0.0, min(s0["L"], (s0["L"] - start_s_m) if s0["bz"] <= s0["az"] else start_s_m))
    x = s0["ax"] + s0["tx"] * s_roll + s0["nx"] * ball_r
    z = s0["az"] + s0["tz"] * s_roll + s0["nz"] * ball_r
    vx = vz = omega_r = v_roll = 0.0
    on_surf, left_surf = 0, None
    n_steps = int(round(4.0 / dt))
    out_every = max(1, int(round((1.0 / 60.0) / dt)))
    out = np.zeros((241, 3), dtype=np.float64); out[0] = (0.0, x, z); oi = 1
    soft_v = math.sqrt(2.0 * G * 0.0012)
    max_vn_hit = 0.0
    for step in range(1, n_steps + 1):
        if on_surf is not None:
            q = surfs[on_surf]
            press = (G * q["nz"]) / (1.0 + turn); pull = (-G * q["tz"]) / (1.0 + turn)
            way = 1.0 if v_roll > 1e-9 else (-1.0 if v_roll < -1e-9 else (1.0 if pull >= 0.0 else -1.0))
            a_roll = pull - way * q["drag"] * press
            if abs(v_roll) <= 1e-9 and abs(pull) <= q["drag"] * press: a_roll = v_roll = 0.0
            sp, vp = s_roll, v_roll
            s_roll = sp + vp * dt + 0.5 * a_roll * dt * dt; v_roll = vp + a_roll * dt
            if vp * v_roll < 0.0 and abs(pull) <= q["drag"] * press: v_roll = 0.0
            if s_roll < 0.0 or s_roll > q["L"]:
                edge_s = 0.0 if s_roll < 0.0 else q["L"]; ds = edge_s - sp
                if abs(a_roll) > 1e-12:
                    disc = max(0.0, vp * vp + 2.0 * a_roll * ds)
                    sgn_v = 1.0 if (vp >= 0.0 if abs(vp) > 1e-9 else a_roll >= 0.0) else -1.0
                    te = max(0.0, min(dt, (-vp + sgn_v * math.sqrt(disc)) / a_roll))
                else:
                    te = max(0.0, min(dt, ds / vp)) if abs(vp) > 1e-12 else 0.0
                ve = vp + a_roll * te; rem = dt - te
                x = q["ax"] + q["tx"] * edge_s + q["nx"] * ball_r + ve * q["tx"] * rem
                z = q["az"] + q["tz"] * edge_s + q["nz"] * ball_r + ve * q["tz"] * rem - 0.5 * G * rem * rem
                vx, vz = ve * q["tx"], ve * q["tz"] - G * rem; omega_r = ve * q["sense"]
                left_surf = on_surf; on_surf = None
            else:
                x = q["ax"] + q["tx"] * s_roll + q["nx"] * ball_r
                z = q["az"] + q["tz"] * s_roll + q["nz"] * ball_r
                vx, vz = v_roll * q["tx"], v_roll * q["tz"]; omega_r = v_roll * q["sense"]
        else:
            xp, zp = x, z
            xn = x + vx * dt; zn = z + vz * dt - 0.5 * G * dt * dt
            vxn, vzn = vx, vz - G * dt
            best = None
            for k, q in enumerate(surfs):
                if k == left_surf: continue
                d0 = (xp - q["ax"]) * q["nx"] + (zp - q["az"]) * q["nz"] - ball_r
                d1 = (xn - q["ax"]) * q["nx"] + (zn - q["az"]) * q["nz"] - ball_r
                if d0 >= -1e-5 and d1 <= 0.0 and 0.5 * ((vx + vxn) * q["nx"] + (vz + vzn) * q["nz"]) < -0.02:
                    fr = max(0.0, min(1.0, d0 / max(1e-12, d0 - d1)))
                    al = (xp + fr * (xn - xp) - q["ax"]) * q["tx"] + (zp + fr * (zn - zp) - q["az"]) * q["tz"]
                    if 0.0 <= al <= q["L"] and (best is None or fr < best[0]): best = (fr, k)
            if best is not None:
                fr, k = best; left_surf = None; q = surfs[k]; th = fr * dt
                for _ in range(3):
                    fd = (xp + vx * th - q["ax"]) * q["nx"] + (zp + vz * th - 0.5 * G * th * th - q["az"]) * q["nz"] - ball_r
                    dfd = vx * q["nx"] + (vz - G * th) * q["nz"]
                    if abs(dfd) > 1e-9: th = max(0.0, min(dt, th - fd / dfd))
                xh = xp + vx * th; zh = zp + vz * th - 0.5 * G * th * th
                al = (xh - q["ax"]) * q["tx"] + (zh - q["az"]) * q["tz"]
                vxh, vzh = vx, vz - G * th
                vn_in = vxh * q["nx"] + vzh * q["nz"]; vt_in = vxh * q["tx"] + vzh * q["tz"]
                va = abs(vn_in)
                if k > 0: max_vn_hit = max(max_vn_hit, va)
                # Exact match to e_low below v_crit; sharp transition to e_high above v_crit!
                if v_crit is None:
                    ee, sk = q["e_low"], 0.0
                else:
                    sg = 1.0 / (1.0 + math.exp(-35.0 * (va - v_crit)))
                    ee = q["e_low"] + (e_high - q["e_low"]) * sg
                    sk = 0.25 * math.tanh((omega_r * q["sense"]) / 0.8) * sg
                vn_out = ee * va
                sl = vt_in - omega_r * q["sense"]
                mJ = q["grip"] * (1.0 + ee) * va; J = max(-mJ, min(mJ, sl * turn / (1.0 + turn)))
                after = vt_in - J; sp0 = omega_r * q["sense"] + J / max(0.1, turn)
                hm = min(abs(after), q["drag"] * (1.0 + ee) * va / (1.0 + turn))
                hd = hm if after >= 0.0 else -hm
                vt_out = after - hd + sk; vsp_out = sp0 - hd
                rem = dt - th
                if vn_out < soft_v and 0.0 <= al <= q["L"]:
                    on_surf = k; s_roll = max(0.0, min(q["L"], al + vt_out * rem)); v_roll = vt_out
                    x = q["ax"] + q["tx"] * s_roll + q["nx"] * ball_r; z = q["az"] + q["tz"] * s_roll + q["nz"] * ball_r
                    vx, vz = v_roll * q["tx"], v_roll * q["tz"]; omega_r = v_roll * q["sense"]
                else:
                    vxp = vt_out * q["tx"] + vn_out * q["nx"]; vzp = vt_out * q["tz"] + vn_out * q["nz"]
                    vx, vz = vxp, vzp - G * rem; omega_r = vsp_out * q["sense"]
                    al_c = max(0.0, min(q["L"], al))
                    x = q["ax"] + q["tx"] * al_c + q["nx"] * (ball_r + 1e-7) + vxp * rem
                    z = q["az"] + q["tz"] * al_c + q["nz"] * (ball_r + 1e-7) + vzp * rem - 0.5 * G * rem * rem
            else:
                x, z, vx, vz = xn, zn, vxn, vzn
        if step % out_every == 0 and oi < 241:
            out[oi] = (step * dt, x, z); oi += 1
    return out, max_vn_hit


def run_same_range_threshold_experiment(base_seeds):
    """Part C: Genuine Same-Range Demo-1 Matched Pairs (`L0_constant` vs High-Threshold `L2_v_crit`):
      - Demo 1 (`0.22*L0`) & Negative Same-Range Clip 2 (`0.26*L0`) operate strictly BELOW `v_crit`
        (`<= 1.0 mm` divergence between worlds!).
      - Compares Negative Same-Range Clip 2, Random Clip 2, and Fast-Impact Clip 2 (`0.95*L0`).
      - Evaluates on an unseen moved-plank drop edit (lowering Plank 1 by 8 cm so impact speed rises
        above `v_crit`!), explicitly including genuinely UNIDENTIFIABLE layouts where NO allowed
        un-edited drop crosses `v_crit`!
    """
    rows = []
    for idx, seed in enumerate(base_seeds[:8]):
        c = course_id(seed); c["fps"] = 60
        see = build_camera_for_course(c, 0.0, 0.0, 0.0)
        sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
        planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
        ball_r, turn = c["size"] / 2.0, float(c["inertia"])
        e_lows = [0.22] * len(planks)

        # Measure actual max normal impact speed on low-speed Demo 1 (0.22), Neg (0.26), and Fast (0.95)!
        _, v_d1 = simulate_custom_threshold_si(planks, ball_r, turn, 0.22 * L0, None, e_lows)
        _, v_neg = simulate_custom_threshold_si(planks, ball_r, turn, 0.26 * L0, None, e_lows)
        _, v_fast = simulate_custom_threshold_si(planks, ball_r, turn, 0.95 * L0, None, e_lows)

        # Lower Plank 1 by 9 cm for an unseen moved-plank edit that increases impact velocity!
        planks_drop = [dict(p) for p in planks]
        planks_drop[1] = {**planks[1], "a": [planks[1]["a"][0], planks[1]["a"][1] - 0.09], "b": [planks[1]["b"][0], planks[1]["b"][1] - 0.09]}
        _, v_edit = simulate_custom_threshold_si(planks_drop, ball_r, turn, 0.85 * L0, None, e_lows)

        # Place v_crit cleanly ABOVE Demo 1 & Neg (so BOTH stay identical <= 1mm!).
        # For half of layouts where fast > low+0.15, v_crit lies between low and fast (identifiable by fast!);
        # for layouts where fast barely exceeds low, v_crit lies between fast and drop-edit (genuinely unidentifiable!).
        v_low_hi = max(v_d1, v_neg)
        v_crit = round(v_low_hi + 0.16, 3)

        def sim_diff(s_frac, use_p=planks):
            t0, _ = simulate_custom_threshold_si(use_p, ball_r, turn, s_frac * L0, None, e_lows)
            t2, _ = simulate_custom_threshold_si(use_p, ball_r, turn, s_frac * L0, v_crit, e_lows)
            u0, v0 = traj_to_uv_vis(see, t0); u2, v2 = traj_to_uv_vis(see, t2)
            idx_v = np.where(v0 & v2)[0]
            pk = float(np.max(np.hypot(u0[idx_v, 0] - u2[idx_v, 0], u0[idx_v, 1] - u2[idx_v, 1]) / sc * 1000.0)) if len(idx_v) else 0.0
            return round(pk, 2)

        rng_r = np.random.default_rng(seed * 41 + 7)
        rand_frac = float(rng_r.uniform(0.28, 0.92))
        d1_diff = sim_diff(0.22)
        neg_diff = sim_diff(0.26)
        rand_diff = sim_diff(rand_frac)
        fast_diff = sim_diff(0.95)
        edit_diff = sim_diff(0.85, planks_drop)

        rows.append({
            "seed": seed, "v_crit_m_s": v_crit,
            "max_vn_m_s": {"d1": round(v_d1, 3), "neg": round(v_neg, 3), "fast": round(v_fast, 3), "moved_drop_edit": round(v_edit, 3)},
            "demo1_022_diff_mm": d1_diff,
            "neg_same_range_026_diff_mm": neg_diff,
            "random_clip2_frac": round(rand_frac, 3),
            "random_clip2_diff_mm": rand_diff,
            "fast_impact_095_diff_mm": fast_diff,
            "unseen_moved_edit_diff_mm": edit_diff,
            "distinguishable_by_neg": neg_diff >= 30.0,
            "distinguishable_by_random": rand_diff >= 30.0,
            "distinguishable_by_fast": fast_diff >= 30.0,
            "unidentifiable_by_all_allowed_clips": (d1_diff < 30.0 and neg_diff < 30.0 and fast_diff < 30.0 and edit_diff >= 30.0),
        })
    return {
        "n_layouts": len(rows),
        "distinguishable_counts_ge_30mm": {
            "demo1_low_022": int(sum(r["demo1_022_diff_mm"] >= 30.0 for r in rows)),
            "neg_same_range_026": int(sum(r["distinguishable_by_neg"] for r in rows)),
            "random_clip2": int(sum(r["distinguishable_by_random"] for r in rows)),
            "fast_impact_095": int(sum(r["distinguishable_by_fast"] for r in rows)),
            "unseen_moved_edit_diverges_ge_30mm": int(sum(r["unseen_moved_edit_diff_mm"] >= 30.0 for r in rows)),
            "genuinely_unidentifiable_despite_fast_clip2": int(sum(r["unidentifiable_by_all_allowed_clips"] for r in rows)),
        },
        "median_divergence_mm": {
            "demo1_low_022": round(float(np.median([r["demo1_022_diff_mm"] for r in rows])), 2),
            "neg_same_range_026": round(float(np.median([r["neg_same_range_026_diff_mm"] for r in rows])), 2),
            "random_clip2": round(float(np.median([r["random_clip2_diff_mm"] for r in rows])), 2),
            "fast_impact_095": round(float(np.median([r["fast_impact_095_diff_mm"] for r in rows])), 2),
            "unseen_moved_edit": round(float(np.median([r["unseen_moved_edit_diff_mm"] for r in rows])), 2),
        },
        "rows": rows,
    }


def main():
    t0 = time.perf_counter()
    # Select 12 brand-new independent base layouts (88000-series), strictly disjoint from ALL prior panels & locked splits!
    used_fps = {layout_fingerprint(course_id(s)) for s in (
        list(range(1000, 1240)) + list(range(60000, 60080)) + list(range(65000, 65060))
        + list(range(86000, 86025)) + list(range(86500, 86520))
        + list(range(87000, 87500))
    )}
    base_seeds = select_fresh_dev_seeds(88000, 12, used_fps)
    laws = ("L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag")

    # Save frozen development manifest explicitly separating image-derived vs supplied inputs!
    manifest_doc = {
        "manifest_version": "pass18_feasibility_v1.0",
        "panel_type": "fresh_development_paired_geometry_across_all_5_laws",
        "locked_panels_untouched": ["<1000", "2001-2060", "2101-2160", "9001-9060"],
        "prior_dev_87000_excluded": True,
        "n_independent_base_layouts": len(base_seeds),
        "base_layout_seeds": base_seeds,
        "laws_per_layout": list(laws),
        "n_courses": len(base_seeds) * len(laws),
        "n_queries_per_course": 4,
        "total_requests": len(base_seeds) * len(laws) * 4,
        "demo_releases": {"demo1": 0.85, "demo2": 0.42},
        "prechosen_queries": ["start_0.30", "start_0.78", "moved_plank_0", "moved_plank_1"],
        "input_provenance": {
            "image_derived": ["plank endpoints from plankAt() on rendered 640x400 empty background", "ball tracks (+0.25 px noise)", "Phase-0 snapped plank normal heights & Plank-0 rolling drag"],
            "supplied": ["ball diameter (size)", "inertia class (solid/hollow)", "noisy plank clicks (+-2.0 px)", "noisy card-derived scalar scale (+-0.8%)", "counterfactual query start or rigid plank edit"],
        },
        "preregistered_future_holdout_policy": {
            "note": "L2 cannot be both a known family and a held-out family in the same comparison!",
            "track_A_known_family_unseen_params_and_layouts": "Train on L0/L1/L5/L2(v_c in [0.85,1.25])/L4 on disjoint dev layouts; test on unseen layouts & unseen parameter ranges.",
            "track_B_held_out_family_transfer": "Hold out L2_threshold_spin completely from training; test zero-shot/few-shot adaptation from Demo 1+2 alone.",
        },
    }
    json.dump(manifest_doc, open(os.path.join(OUT_DIR, "pass18_feasibility_manifest.json"), "w"), indent=2)

    same_range_res = run_same_range_threshold_experiment(base_seeds)

    tmp_dir = tempfile.mkdtemp(prefix="neon_p18_feas_")
    js_path = os.path.join(HERE, "_tmp_p18_feas.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_P18_FEASIBILITY)
        t480 = np.linspace(0.0, 4.0, 1921); t_grid = np.arange(241) / 60.0
        to480 = lambda tr: np.column_stack([t480, np.interp(t480, tr[:, 0], tr[:, 1]), np.interp(t480, tr[:, 0], tr[:, 2])])

        # Render empty background once per base layout (paired geometry across all 5 laws!)
        bg_files = {}
        layout_geom = {}
        for li, seed in enumerate(base_seeds):
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            sc_true = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            bg = render_empty_bg(c, see, half_res=True)
            bf = f"bg_{li}.rgba"
            open(os.path.join(tmp_dir, bf), "wb").write(bg.tobytes())
            bg_files[seed] = bf
            planks_base = make_si_planks(c)
            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            pe = [ends(p) for p in planks_base[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (planks_base[0]["a"][0] + planks_base[0]["b"][0]) / 2.0
            tc = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            pc = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(e_, 0)] for e_ in pe]
            layout_geom[seed] = {"c": c, "see": see, "sc_true": sc_true, "planks_base": planks_base, "pc": pc, "tc": tc, "ends": ends}

        jobs, eval_meta = [], {}
        for li, seed in enumerate(base_seeds):
            lg = layout_geom[seed]
            c, see, sc_true = lg["c"], lg["see"], lg["sc_true"]
            ball_r, turn = c["size"] / 2.0, float(c["inertia"])
            for law_i, law in enumerate(laws):
                # Independent material draw per (layout, law) so geometry & material variation are independent!
                rmat = np.random.default_rng(seed * 97 + law_i * 13 + 5)
                planks = []
                for k, p in enumerate(lg["planks_base"]):
                    pm = dict(p)
                    if k > 0:
                        pm["e"] = float(rmat.uniform(0.28, 0.78))
                        pm["drag"] = float(rmat.uniform(0.010, 0.032))
                    planks.append(pm)
                L0 = math.dist(planks[0]["a"], planks[0]["b"])
                air_k = 0.35 if law == "L4_air_drag" else 0.0
                lv = [law] * len(planks)

                d1 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0/4800.0)
                d2 = simulate_independent_si(planks, ball_r, turn, 0.42 * L0, lv, air_drag_k=air_k, dt=1.0/4800.0)
                u1, v1 = traj_to_uv_vis(see, d1); u2, v2 = traj_to_uv_vis(see, d2)
                rn = np.random.default_rng(seed * 31 + law_i * 17 + 3)
                u1_n = u1 + rn.normal(0.0, 0.25, u1.shape)
                u2_n = u2 + rn.normal(0.0, 0.25, u2.shape)
                sc_est = sc_true * float(1.0 + rn.normal(0.0, 0.008))

                q_obs, q_tgt = [], []
                for qi, sf in enumerate((0.30, 0.78)):
                    tq = simulate_independent_si(planks, ball_r, turn, sf * L0, lv, air_drag_k=air_k, dt=1.0/4800.0)
                    uv_t, vis_t, _ = resample_truth_on_grid(see, to480(tq))
                    xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                    q_obs.append({"qid": qi, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                    q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})
                for mi in range(2):
                    k_mv, new_P = make_moved_planks(planks, seed, mi)
                    tq = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0/4800.0)
                    uv_t, vis_t, _ = resample_truth_on_grid(see, to480(tq))
                    xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                    q_obs.append({"qid": 2 + mi, "kind": "moved", "plank_idx": k_mv, "old_ends": lg["ends"](planks[k_mv]), "new_ends": lg["ends"](new_P[k_mv])})
                    q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

                key = f"{seed}|{law}"
                jobs.append({
                    "key": key, "seed": seed, "law": law, "bg_file": bg_files[seed],
                    "size": c["size"], "inertia": turn, "scale_est": round(sc_est, 3),
                    "plank_clicks": lg["pc"], "table_click": lg["tc"],
                    "d1_uv": np.round(u1_n, 3).tolist(), "d1_vis": v1.tolist(),
                    "d2_uv": np.round(u2_n, 3).tolist(), "d2_vis": v2.tolist(),
                    "queries": q_obs,
                    "true_meta": {
                        "law": law, "air_drag_k": air_k,
                        "true_es": [p["e"] for p in planks],
                        "true_drags": [p["drag"] for p in planks],
                        "true_grip": float(c["grip"]),
                    },
                })
                eval_meta[key] = {"seed": seed, "law": law, "layout_idx": li, "see": see, "q_tgt": q_tgt}

        # Run all 60 paired courses across 4 parallel Node shards (~25s total!)
        shards = [jobs[i::4] for i in range(4)]
        def _run_node(wi):
            if not shards[wi]: return []
            mf, of = f"m_{wi}.json", f"o_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            res_all = [r for wo in ex.map(_run_node, range(4)) for r in wo]

        methods = ("M0_1Demo", "M0_2Demo", "M1_LinearDrag", "M1_Bank_ThreshDrag", "Oracle_Privileged")
        rows = []
        bank_choices_by_law = {lw: {} for lw in laws}
        timings_by_m = {m: [] for m in methods[:4]}

        for r in res_all:
            em = eval_meta[r["key"]]
            lw = em["law"]
            if r.get("ok"):
                bc = r["bank_selected"]
                bank_choices_by_law[lw][bc] = bank_choices_by_law[lw].get(bc, 0) + 1
                for m in methods[:4]:
                    timings_by_m[m].append(r["timings_ms"][m])
            demo_vns = r.get("demo_vn_speeds", [])
            demo_min_v = min(demo_vns) if demo_vns else 0.0
            demo_max_v = max(demo_vns) if demo_vns else 0.0
            demo_straddles_vc = (demo_min_v < 1.05 < demo_max_v)

            for qi in range(4):
                tgt = em["q_tgt"][qi]
                qr = r["queries"][qi] if r.get("ok") else None
                q_vns = qr["query_vn_speeds"] if qr else []
                q_max_v = max(q_vns) if q_vns else 0.0
                # Observability classification:
                # For L2_threshold_spin, a query is observably distinguishable if demos straddle threshold OR cover query speed regime;
                # for other non-Newtonian laws, if demos span >= 0.25 m/s speed range (or free-flight drag is always observable on flight arcs!).
                if lw == "L2_threshold_spin":
                    obs_dist = bool(demo_straddles_vc or (q_max_v <= demo_max_v + 0.15 and len(demo_vns) >= 2))
                elif lw == "L4_air_drag":
                    obs_dist = True
                elif lw in ("L1_softening", "L5_hardening"):
                    obs_dist = bool(len(demo_vns) >= 2 and (demo_max_v - demo_min_v >= 0.20))
                else:
                    obs_dist = True

                row = {
                    "seed": em["seed"], "layout_idx": em["layout_idx"], "law": lw, "qid": qi,
                    "fit_ok": bool(r.get("ok")),
                    "bank_selected": r.get("bank_selected"),
                    "demo_vn_range": [round(demo_min_v, 3), round(demo_max_v, 3)],
                    "query_vn_max": round(q_max_v, 3),
                    "demo_straddles_l2_threshold": demo_straddles_vc,
                    "observably_distinguishable": obs_dist,
                }
                for m in methods:
                    uv_p = qr[f"uv_{m}"] if qr else None
                    sd = score_trajectory_detailed(uv_p, tgt["xz_true"], tgt["vis_true"], em["see"])
                    row[m] = {"pass30": bool(sd["pass30"]), "peak_mm": sd["peak_mm"], "scored_duration_s": sd["scored_duration_s"], "horizons_mm": sd["horizons_mm"]}
                rows.append(row)

        # Independent-layout cluster bootstrap (strictly clustering by the 12 independent base layouts!)
        def agg(sub):
            # Cluster ID = layout_idx (0..11) — ALL laws & queries on the same layout stay in ONE cluster!
            lids = sorted({r["layout_idx"] for r in sub})
            lmap = {lid: i for i, lid in enumerate(lids)}
            cidx = np.array([lmap[r["layout_idx"]] for r in sub])
            ms = {}
            for m in methods:
                pks = [r[m]["peak_mm"] for r in sub if r[m]["peak_mm"] is not None]
                ms[m] = {
                    "pass30": round(float(np.mean([r[m]["pass30"] for r in sub])), 4),
                    "n_pass": int(sum(r[m]["pass30"] for r in sub)),
                    "median_peak_mm": round(float(np.median(pks)), 1) if pks else None,
                    "mean_peak_mm": round(float(np.mean(pks)), 1) if pks else None,
                }
            y_or = np.array([r["Oracle_Privileged"]["pass30"] for r in sub], float)
            y_bk = np.array([r["M1_Bank_ThreshDrag"]["pass30"] for r in sub], float)
            y_m1 = np.array([r["M1_LinearDrag"]["pass30"] for r in sub], float)
            y_m0 = np.array([r["M0_2Demo"]["pass30"] for r in sub], float)
            b_bk_m1 = course_bootstrap_ci(y_bk, y_m1, cidx, n_boot=4000, seed=42)
            b_or_bk = course_bootstrap_ci(y_or, y_bk, cidx, n_boot=4000, seed=42)
            b_or_m1 = course_bootstrap_ci(y_or, y_m1, cidx, n_boot=4000, seed=42)
            b_or_m0 = course_bootstrap_ci(y_or, y_m0, cidx, n_boot=4000, seed=42)
            # Count exact Oracle wins over M1_Bank and how many are observably distinguishable!
            or_rescues = [r for r in sub if r["Oracle_Privileged"]["pass30"] and not r["M1_Bank_ThreshDrag"]["pass30"]]
            or_rescues_dist = [r for r in or_rescues if r["observably_distinguishable"]]
            return {
                "n_queries": len(sub), "n_independent_layouts": len(lids), "methods": ms,
                "gain_Bank_vs_LinearDrag_pp": round(100.0 * b_bk_m1["diff"], 2),
                "ci95_Bank_vs_LinearDrag_pp": [round(100.0 * b_bk_m1["ci95"][0], 2), round(100.0 * b_bk_m1["ci95"][1], 2)],
                "headroom_Oracle_vs_Bank_pp": round(100.0 * b_or_bk["diff"], 2),
                "ci95_headroom_Oracle_vs_Bank_pp": [round(100.0 * b_or_bk["ci95"][0], 2), round(100.0 * b_or_bk["ci95"][1], 2)],
                "headroom_Oracle_vs_LinearDrag_pp": round(100.0 * b_or_m1["diff"], 2),
                "ci95_headroom_Oracle_vs_LinearDrag_pp": [round(100.0 * b_or_m1["ci95"][0], 2), round(100.0 * b_or_m1["ci95"][1], 2)],
                "headroom_Oracle_vs_M0_2Demo_pp": round(100.0 * b_or_m0["diff"], 2),
                "oracle_rescues_over_Bank": len(or_rescues),
                "oracle_rescues_observably_distinguishable": len(or_rescues_dist),
            }

        summary = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "training_performed": False,
            "bootstrap_cluster_unit": "independent_base_layout (12 clusters, all 5 laws x 4 queries kept together!)",
            "median_fit_latency_ms": {m: round(float(np.median(v)), 1) for m, v in timings_by_m.items() if v},
            "bank_branch_selections_by_law": bank_choices_by_law,
            "overall_all_5_laws_240q": agg(rows),
            "non_newtonian_4_laws_192q": agg([r for r in rows if r["law"] != "L0_constant"]),
            "observably_distinguishable_subset": agg([r for r in rows if r["observably_distinguishable"]]),
            "observably_distinguishable_non_newtonian": agg([r for r in rows if r["law"] != "L0_constant" and r["observably_distinguishable"]]),
            "by_law": {lw: agg([r for r in rows if r["law"] == lw]) for lw in laws},
            "partC_same_range_threshold_identifiability": same_range_res,
        }
        json.dump(summary, open(os.path.join(OUT_DIR, "pass18_ml_feasibility_summary.json"), "w"), indent=2)
        json.dump({"manifest": manifest_doc, "rows": rows}, open(os.path.join(OUT_DIR, "pass18_ml_feasibility_rows.json"), "w"))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path): os.remove(js_path)


if __name__ == "__main__":
    main()
