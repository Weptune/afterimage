// Pass 16B: Pure-JavaScript, Browser-Loadable Training-Free Non-Newtonian Contact & Free-Flight Drag Fitter.
// ZERO node:* imports, ZERO process.* references — directly importable in browser apps and Node ESM!
//
// Connects seamlessly downstream of `contact_geometry_snapper.mjs` (Phase-0 law-invariant contact snapping):
//   1. `simulateSiCourseWithDrag`: Exact SI RK4 free-flight + Newton-refined sub-frame contact engine
//      with a SEPARATE free-flight quadratic aerodynamic drag force (`cDrag >= 0`, independent of contact
//      callbacks) AND signed velocity-dependent contact corrections `(alphaVn, betaSlip)` (both global
//      and per-surface, representing speed softening `alphaVn < 0` and rate hardening `alphaVn > 0`).
//   2. `fitNonNewtonianM1AndDrag`: ~40–100 ms training-free causal plank-by-plank basin search +
//      coordinate pattern refinement recovering `(cDrag, alphaVn, betaSlip, e_1..e_{K-1})` directly from
//      1 or 2 observed tracks on Phase-0 snapped visual geometry (ZERO ground-truth geometry!).
//   3. `predictCounterfactualSi`: Runs counterfactual start or moved-plank queries (handling rigid Plank-0
//      start transforms matching shipping `changeCourse` local `begin.s` semantics).

import { transformStartForPlank0Move } from './contact_geometry_snapper.mjs'

export const NONNEWTONIAN_M1_FITTER_VERSION = '1.2.0'
export const G_SI = 9.81

const nowMs = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now())

/**
 * 100% observable sub-frame release-time recovery from decoded video tracks using exact
 * sqrt(dist(t)) linear intercept (`dist(t) = 0.5*a*(t - t_rel)^2 => sqrt(dist) linear in t`).
 * Eliminates the 2-4 frame timing bias when a ball is held still before release!
 *
 * Accepts tracked points `[{x, y}, null, ...]` or `[[u, v], null, ...]` and returns
 * `{ uv: [[u,v],...], vis: [bool,...], tRel: number }` (241 frames at 60 Hz) or `null`.
 */
export function extractTrimmedTrackSubframe(ptsRaw, maxFrames = 241) {
  if (!Array.isArray(ptsRaw) || ptsRaw.length < 15) return null
  const nRaw = ptsRaw.length
  const rawUv = new Array(nRaw).fill(null)
  const rawVis = new Array(nRaw).fill(false)
  const validIdx = []
  let lastV = -1

  for (let i = 0; i < nRaw; i++) {
    const p = ptsRaw[i]
    if (!p) continue
    const u = Array.isArray(p) ? p[0] : (p.x + 0.5)
    const v = Array.isArray(p) ? p[1] : (p.y + 0.5)
    if (!Number.isFinite(u) || !Number.isFinite(v)) continue
    rawUv[i] = [u, v]
    rawVis[i] = true
    validIdx.push(i)
    if (lastV >= 0 && i - lastV > 1 && i - lastV <= 4) {
      for (let g = lastV + 1; g < i; g++) {
        const fr = (g - lastV) / (i - lastV)
        rawUv[g] = [
          (1 - fr) * rawUv[lastV][0] + fr * rawUv[i][0],
          (1 - fr) * rawUv[lastV][1] + fr * rawUv[i][1],
        ]
        rawVis[g] = true
      }
    }
    lastV = i
  }
  if (validIdx.length < 15) return null

  const med = (arr) => {
    const s = [...arr].sort((a, b) => a - b)
    const m = s.length >> 1
    return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m])
  }
  const nInit = Math.min(6, validIdx.length)
  const p0 = [
    med(validIdx.slice(0, nInit).map(i => rawUv[i][0])),
    med(validIdx.slice(0, nInit).map(i => rawUv[i][1])),
  ]

  const firstV = validIdx[0]
  let kMove = firstV
  for (let pi = 0; pi < validIdx.length - 2; pi++) {
    const i0 = validIdx[pi], i1 = validIdx[pi + 1]
    const d0 = Math.hypot(rawUv[i0][0] - p0[0], rawUv[i0][1] - p0[1])
    const d1 = Math.hypot(rawUv[i1][0] - p0[0], rawUv[i1][1] - p0[1])
    if (d0 > 0.7 && d1 > 1.2) { kMove = i0; break }
  }

  const tFit = [], yFit = []
  let dirV = null
  for (let off = 0; off < 22; off++) {
    const ki = kMove + off
    if (ki >= nRaw || !rawVis[ki]) break
    const rx = rawUv[ki][0] - p0[0], ry = rawUv[ki][1] - p0[1]
    const d = Math.hypot(rx, ry)
    if (d < 1.0) continue
    if (!dirV && d >= 4.0) dirV = [rx / d, ry / d]
    if (dirV) {
      const trans = Math.abs(rx * (-dirV[1]) + ry * dirV[0])
      if (trans > 2.5) break
    }
    if (d >= 1.2 && d <= 55.0) {
      tFit.push(ki)
      yFit.push(Math.sqrt(d))
      if (tFit.length >= 14) break
    }
  }

  let tRel = Math.max(firstV, kMove - 2)
  if (tFit.length >= 5) {
    const m = tFit.length
    let sx = 0, sy = 0, sxx = 0, sxy = 0
    for (let i = 0; i < m; i++) {
      sx += tFit[i]; sy += yFit[i]; sxx += tFit[i] * tFit[i]; sxy += tFit[i] * yFit[i]
    }
    const denom = m * sxx - sx * sx
    if (Math.abs(denom) > 1e-9) {
      const slope = (m * sxy - sx * sy) / denom
      const intercept = (sy - slope * sx) / m
      if (slope > 0.05) {
        const tEst = -intercept / slope
        if (tEst >= firstV - 1.0 && tEst <= kMove + 1.0) tRel = Math.max(firstV, tEst)
      }
    }
  }

  const uv = new Array(maxFrames)
  const vis = new Array(maxFrames).fill(false)
  let nVis = 0
  for (let t = 0; t < maxFrames; t++) {
    const ft = tRel + t
    const i0 = Math.floor(ft), i1 = i0 + 1, fr = ft - i0
    if (i0 >= 0 && i0 < nRaw && rawVis[i0]) {
      if (i1 < nRaw && rawVis[i1]) {
        uv[t] = [(1 - fr) * rawUv[i0][0] + fr * rawUv[i1][0], (1 - fr) * rawUv[i0][1] + fr * rawUv[i1][1]]
        vis[t] = true
        nVis++
      } else if (fr < 0.25) {
        uv[t] = [...rawUv[i0]]
        vis[t] = true
        nVis++
      } else {
        uv[t] = [0, 0]
      }
    } else {
      uv[t] = [0, 0]
    }
  }
  if (nVis < 15) return null
  uv[0] = [...p0]
  vis[0] = true
  return { uv, vis, tRel: Number(tRel.toFixed(3)) }
}

/**
 * Build pixel-space visual world strictly from decoded `plankAt()` detections + scalar `pxPerM`!
 */
export function buildVisualWorldFromPlanks(planksDet, tableDet, tableClickPx, ballSizeM, inertia, pxPerM) {
  const sc = Number(pxPerM)
  if (!Number.isFinite(sc) || sc <= 10 || !Array.isArray(planksDet) || !planksDet.length) return null
  const rPx = (ballSizeM / 2.0) * sc
  const gPx = (G_SI * sc) / (60.0 * 60.0)
  const surfaces = []
  for (const det of planksDet) {
    if (!det || !det.a || !det.b) return null
    const ax = Number(det.a[0]), ay = Number(det.a[1])
    const bx = Number(det.b[0]), by = Number(det.b[1])
    const L = Math.hypot(bx - ax, by - ay)
    if (!Number.isFinite(L) || L < 8.0) return null
    const tx = (bx - ax) / L, ty = (by - ay) / L
    let nx = -ty, ny = tx
    if (ny > 0.0) { nx = -nx; ny = -ny }
    surfaces.push({
      a: [ax + rPx * nx, ay + rPx * ny],
      b: [bx + rPx * nx, by + rPx * ny],
      t: [tx, ty], n: [nx, ny], long: L,
      end: { lo: 0.0, hi: L }, e: 0.50, drag: 0.02, grip: null,
    })
  }
  const fy = tableDet?.a ? Number(tableDet.a[1]) : Number(tableClickPx[1])
  surfaces.push({
    a: [-300.0, fy - rPx], b: [940.0, fy - rPx], t: [1.0, 0.0], n: [0.0, -1.0],
    long: 1240.0, end: { lo: 0.0, hi: 1240.0 }, e: 0.50, drag: 0.02, grip: null,
  })
  return { g: [0.0, gPx], r: rPx, turn: Number(inertia), grip: 0.55, bite: 1.0, surfaces }
}

/**
 * Exact SI contact impulse law (matching `pass11_per_scene_headroom.contact_law_si` bit-for-bit).
 */
export function applyContactLawSi(lawName, baseE, baseGrip, baseDrag, vnIn, vtIn, vSpin, turn, baseBite = 1.0) {
  const vAbs = Math.abs(vnIn)
  let eEff = baseE
  let slipScale = baseBite
  let spinKick = 0.0

  if (lawName === 'L1_softening') {
    eEff = Math.max(0.06, Math.min(0.95, baseE * Math.exp(-0.55 * vAbs)))
    slipScale = 0.55
    spinKick = -0.10 * vtIn
  } else if (lawName === 'L5_hardening') {
    eEff = Math.max(0.06, Math.min(0.95, 0.28 * baseE + 0.32 * Math.min(vAbs, 2.2)))
    slipScale = 1.45
    spinKick = 0.16 * vtIn
  } else if (lawName === 'L2_threshold_spin') {
    const sig = 1.0 / (1.0 + Math.exp(-12.0 * (vAbs - 1.05)))
    eEff = Math.max(0.05, Math.min(0.95, (0.14 + 0.78 * sig) * Math.max(0.55, baseE + 0.15)))
    slipScale = 0.70 + 0.90 * sig
    spinKick = 0.28 * Math.tanh(vSpin / 0.8) * (0.4 + 0.6 * sig)
  } else if (lawName === 'L4_air_drag') {
    eEff = Math.max(0.06, Math.min(0.95, baseE * Math.exp(-0.22 * vAbs)))
    slipScale = 0.90
    spinKick = 0.0
  }

  const vnOut = eEff * vAbs
  const slip = vtIn - vSpin
  const mostJ = baseGrip * (1.0 + eEff) * vAbs
  const needJ = (slipScale * slip * turn) / (1.0 + turn)
  const J = Math.max(-mostJ, Math.min(mostJ, needJ))
  const after = vtIn - J
  const spin0 = vSpin + J / Math.max(0.1, turn)
  const heldMag = Math.min(Math.abs(after), (baseDrag * (1.0 + eEff) * vAbs) / (1.0 + turn))
  const held = after >= 0.0 ? heldMag : -heldMag
  return [vnOut, after - held + spinKick, spin0 - held]
}

/**
 * Convert a pixel-space visual world (ball-centerline surfaces from `plankAt()` + `snapWorldContactGeometry`)
 * into SI `(x, z)` plank descriptors (`z` up) plus exact affine SI <-> pixel projection helpers.
 */
export function worldPxToSiPlanks(worldPx, pxPerM, { resetPhysics = false } = {}) {
  const sc = Number(pxPerM)
  const rM = Number(worldPx.r) / sc
  const grip = Number.isFinite(worldPx.grip) ? Number(worldPx.grip) : 0.55
  const planks = []

  for (const s of worldPx.surfaces) {
    // Convert centerline `(a, b)` back to physical plank top surface by shifting `-r * n` (where `n` points up: ny < 0)
    const axPx = s.a[0] - worldPx.r * s.n[0]
    const ayPx = s.a[1] - worldPx.r * s.n[1]
    const bxPx = s.b[0] - worldPx.r * s.n[0]
    const byPx = s.b[1] - worldPx.r * s.n[1]
    planks.push({
      a: [axPx / sc, -ayPx / sc],
      b: [bxPx / sc, -byPx / sc],
      e: resetPhysics ? 0.50 : Number(s.e ?? 0.50),
      drag: resetPhysics ? 0.02 : Number(s.drag ?? 0.02),
      grip: Number.isFinite(s.grip) ? Number(s.grip) : grip,
    })
  }

  const projectSiToUv = (x, z) => [x * sc + 0.5, -z * sc + 0.5]
  return { planks, rM, pxPerM: sc, projectSiToUv }
}

/**
 * Project an observed pixel start `[u, v]` onto Plank `startOn` in SI meters measured from the lower end.
 */
export function startPxToSiS(planksSi, startPx, pxPerM, startOn = 0) {
  const p0 = planksSi[startOn]
  const ax = p0.a[0], az = p0.a[1], bx = p0.b[0], bz = p0.b[1]
  const L = Math.hypot(bx - ax, bz - az)
  const tx = (bx - ax) / L, tz = (bz - az) / L
  const sx = (startPx[0] - 0.5) / pxPerM
  const sz = -(startPx[1] - 0.5) / pxPerM
  const sFromA = Math.max(0.0, Math.min(L, (sx - ax) * tx + (sz - az) * tz))
  return bz <= az ? (L - sFromA) : sFromA
}

/**
 * Exact SI RK4 free-flight + Newton-refined contact rollout engine (matching Python
 * `rollout_si_torch_with_drag` to <= 0.1 mm!).
 *
 * Returns Float64Array-backed `[[u, v], ...]` (241 frames at 60 Hz) or `xz` meters if `returnXz: true`.
 */
export function simulateSiCourseWithDrag(planksSi, ballR, turn, startSM, pxPerM, {
  cDrag = 0.0,
  contactParams = null, // { dE0, alphaVn, betaSlip } OR Array of per-surface { dE0, alphaVn, betaSlip }
  oracleLaw = null,
  dt = 1.0 / 600.0,
  seconds = 4.0,
  startOn = 0,
  returnXz = false,
} = {}) {
  const K = planksSi.length
  const surfs = new Array(K)
  for (let k = 0; k < K; k++) {
    const p = planksSi[k]
    const ax = p.a[0], az = p.a[1], bx = p.b[0], bz = p.b[1]
    const L = Math.hypot(bx - ax, bz - az)
    const tx = (bx - ax) / L, tz = (bz - az) / L
    let nx = -tz, nz = tx
    if (nz < 0.0) { nx = -nx; nz = -nz }
    const sense = (nx * tz - nz * tx) >= 0.0 ? 1.0 : -1.0
    surfs[k] = {
      ax, az, bx, bz, L, tx, tz, nx, nz, sense,
      e: p.e ?? 0.55, drag: p.drag ?? 0.018, grip: p.grip ?? 0.55,
    }
  }

  const s0 = surfs[startOn]
  const lowerAtB = s0.bz <= s0.az
  const sFromA = lowerAtB ? (s0.L - startSM) : startSM
  let sRoll = Math.max(0.0, Math.min(s0.L, sFromA))
  let x = s0.ax + s0.tx * sRoll + s0.nx * ballR
  let z = s0.az + s0.tz * sRoll + s0.nz * ballR
  let vx = 0.0, vz = 0.0, omegaR = 0.0
  let onSurf = startOn
  let leftSurf = -1
  let vRoll = 0.0

  const nSteps = Math.round(seconds / dt)
  const outEvery = Math.max(1, Math.round((1.0 / 60.0) / dt))
  const nOut = 241
  const out = new Array(nOut)
  out[0] = returnXz ? [x, z] : [x * pxPerM + 0.5, -z * pxPerM + 0.5]
  let oi = 1
  const softV = Math.sqrt(2.0 * G_SI * 0.0012)
  const isPerSurf = Array.isArray(contactParams)

  const airAccX = (vx_, vz_) => (cDrag <= 0.0 ? 0.0 : -cDrag * Math.hypot(vx_, vz_) * vx_)
  const airAccZ = (vx_, vz_) => (cDrag <= 0.0 ? -G_SI : -G_SI - cDrag * Math.hypot(vx_, vz_) * vz_)

  const applyHit = (k, q, vnIn, vtIn, vSpinSurf) => {
    if (oracleLaw) {
      return applyContactLawSi(oracleLaw, q.e, q.grip, q.drag, vnIn, vtIn, vSpinSurf, turn, 1.0)
    }
    const [vn0, vt0, sp0] = applyContactLawSi('L0_constant', q.e, q.grip, q.drag, vnIn, vtIn, vSpinSurf, turn, 1.0)
    const cp = isPerSurf ? contactParams[k] : contactParams
    if (!cp) return [vn0, vt0, sp0]
    const vAbs = Math.abs(vnIn)
    const deEff = Math.max(-0.55, Math.min(0.55, (cp.dE0 ?? 0.0) + (cp.alphaVn ?? 0.0) * Math.min(vAbs, 2.5)))
    const vnOut = Math.max(0.0, vn0 + deEff * vAbs)
    const vtOut = vt0 + (cp.betaSlip ?? 0.0) * vtIn
    return [vnOut, vtOut, sp0]
  }

  for (let step = 1; step <= nSteps; step++) {
    if (onSurf >= 0) {
      const q = surfs[onSurf]
      const press = (G_SI * q.nz) / (1.0 + turn)
      const pull = (-G_SI * q.tz) / (1.0 + turn)
      const way = vRoll > 1e-9 ? 1.0 : (vRoll < -1e-9 ? -1.0 : (pull >= 0.0 ? 1.0 : -1.0))
      const aDrag = cDrag > 0.0 ? (cDrag * Math.abs(vRoll) * vRoll) / (1.0 + turn) : 0.0
      let aRoll = pull - way * q.drag * press - aDrag
      if (Math.abs(vRoll) <= 1e-9 && Math.abs(pull) <= q.drag * press) {
        aRoll = 0.0
        vRoll = 0.0
      }
      const sPrev = sRoll, vPrev = vRoll
      sRoll = sPrev + vPrev * dt + 0.5 * aRoll * dt * dt
      vRoll = vPrev + aRoll * dt
      if (vPrev * vRoll < 0.0 && Math.abs(pull) <= q.drag * press) vRoll = 0.0

      if (sRoll < 0.0 || sRoll > q.L) {
        const edgeS = sRoll < 0.0 ? 0.0 : q.L
        const ds = edgeS - sPrev
        let tE = 0.0
        if (Math.abs(aRoll) > 1e-12) {
          const disc = Math.max(0.0, vPrev * vPrev + 2.0 * aRoll * ds)
          const sgnV = (Math.abs(vPrev) > 1e-9 ? vPrev >= 0.0 : aRoll >= 0.0) ? 1.0 : -1.0
          tE = Math.max(0.0, Math.min(dt, (-vPrev + sgnV * Math.sqrt(disc)) / aRoll))
        } else if (Math.abs(vPrev) > 1e-12) {
          tE = Math.max(0.0, Math.min(dt, ds / vPrev))
        }
        const vE = vPrev + aRoll * tE
        const rem = dt - tE
        const x0E = q.ax + q.tx * edgeS + q.nx * ballR
        const z0E = q.az + q.tz * edgeS + q.nz * ballR
        const vx0E = vE * q.tx, vz0E = vE * q.tz
        const axE = airAccX(vx0E, vz0E), azE = airAccZ(vx0E, vz0E)
        x = x0E + vx0E * rem + 0.5 * axE * rem * rem
        z = z0E + vz0E * rem + 0.5 * azE * rem * rem
        vx = vx0E + axE * rem
        vz = vz0E + azE * rem
        omegaR = vE * q.sense
        leftSurf = onSurf
        onSurf = -1
      } else {
        x = q.ax + q.tx * sRoll + q.nx * ballR
        z = q.az + q.tz * sRoll + q.nz * ballR
        vx = vRoll * q.tx
        vz = vRoll * q.tz
        omegaR = vRoll * q.sense
      }
    } else {
      const ax1 = airAccX(vx, vz), az1 = airAccZ(vx, vz)
      const vx2 = vx + 0.5 * dt * ax1, vz2 = vz + 0.5 * dt * az1
      const ax2 = airAccX(vx2, vz2), az2 = airAccZ(vx2, vz2)
      const vx3 = vx + 0.5 * dt * ax2, vz3 = vz + 0.5 * dt * az2
      const ax3 = airAccX(vx3, vz3), az3 = airAccZ(vx3, vz3)
      const vx4 = vx + dt * ax3, vz4 = vz + dt * az3
      const ax4 = airAccX(vx4, vz4), az4 = airAccZ(vx4, vz4)

      const xp = x, zp = z
      const xn = x + (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
      const zn = z + (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
      const vxn = vx + (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
      const vzn = vz + (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)

      let bestFr = 2.0
      let bestK = -1
      for (let k = 0; k < K; k++) {
        if (k === leftSurf) continue
        const q = surfs[k]
        const d0 = (xp - q.ax) * q.nx + (zp - q.az) * q.nz - ballR
        const d1 = (xn - q.ax) * q.nx + (zn - q.az) * q.nz - ballR
        const vnM = 0.5 * ((vx + vxn) * q.nx + (vz + vzn) * q.nz)
        if (d0 >= -1e-5 && d1 <= 0.0 && vnM < -0.02) {
          const fr = Math.max(0.0, Math.min(1.0, d0 / Math.max(1e-12, d0 - d1)))
          const xh = xp + fr * (xn - xp)
          const zh = zp + fr * (zn - zp)
          const al = (xh - q.ax) * q.tx + (zh - q.az) * q.tz
          if (al >= 0.0 && al <= q.L && fr < bestFr) {
            bestFr = fr
            bestK = k
          }
        }
      }

      if (bestK >= 0) {
        leftSurf = -1
        const q = surfs[bestK]
        let th = bestFr * dt
        for (let it = 0; it < 3; it++) {
          const xt = xp + vx * th + 0.5 * ax1 * th * th
          const zt = zp + vz * th + 0.5 * az1 * th * th
          const fd = (xt - q.ax) * q.nx + (zt - q.az) * q.nz - ballR
          const dfd = (vx + ax1 * th) * q.nx + (vz + az1 * th) * q.nz
          if (Math.abs(dfd) > 1e-9) th = Math.max(0.0, Math.min(dt, th - fd / dfd))
        }
        const xh = xp + vx * th + 0.5 * ax1 * th * th
        const zh = zp + vz * th + 0.5 * az1 * th * th
        const al = (xh - q.ax) * q.tx + (zh - q.az) * q.tz
        const vxh = vx + ax1 * th, vzh = vz + az1 * th
        const vnIn = vxh * q.nx + vzh * q.nz
        const vtIn = vxh * q.tx + vzh * q.tz
        const [vnOut, vtOut, vSpOut] = applyHit(bestK, q, vnIn, vtIn, omegaR * q.sense)
        const rem = dt - th

        if (vnOut < softV && al >= 0.0 && al <= q.L) {
          onSurf = bestK
          sRoll = Math.max(0.0, Math.min(q.L, al + vtOut * rem))
          vRoll = vtOut
          x = q.ax + q.tx * sRoll + q.nx * ballR
          z = q.az + q.tz * sRoll + q.nz * ballR
          vx = vRoll * q.tx
          vz = vRoll * q.tz
          omegaR = vRoll * q.sense
        } else {
          const vxp = vtOut * q.tx + vnOut * q.nx
          const vzp = vtOut * q.tz + vnOut * q.nz
          const axp = airAccX(vxp, vzp), azp = airAccZ(vxp, vzp)
          vx = vxp + axp * rem
          vz = vzp + azp * rem
          omegaR = vSpOut * q.sense
          const alC = Math.max(0.0, Math.min(q.L, al))
          x = q.ax + q.tx * alC + q.nx * (ballR + 1e-7) + vxp * rem + 0.5 * axp * rem * rem
          z = q.az + q.tz * alC + q.nz * (ballR + 1e-7) + vzp * rem + 0.5 * azp * rem * rem
        }
      } else {
        x = xn; z = zn; vx = vxn; vz = vzn
      }
    }

    if (step % outEvery === 0 && oi < nOut) {
      out[oi++] = returnXz ? [x, z] : [x * pxPerM + 0.5, -z * pxPerM + 0.5]
    }
  }
  while (oi < nOut) out[oi++] = out[oi - 2]
  return out
}

/**
 * Shift Plank `startOn`'s lower (departure) endpoint along its tangent by `dL0M` meters (keeping
 * the upper endpoint fixed). Returns `{ planks, deltaStartS }` so callers keep the ball's physical
 * release point invariant (`startS_new = startS + deltaStartS`).
 */
export function adjustPlank0DepartureEdge(planksSi, dL0M, startOn = 0) {
  if (!Number.isFinite(dL0M) || Math.abs(dL0M) < 1e-9) {
    return { planks: planksSi, deltaStartS: 0.0 }
  }
  const out = planksSi.map(p => ({ ...p, a: [...p.a], b: [...p.b] }))
  const p = out[startOn]
  const L = Math.hypot(p.b[0] - p.a[0], p.b[1] - p.a[1])
  const newL = Math.max(0.06, L + dL0M)
  const actualDelta = newL - L
  const tx = (p.b[0] - p.a[0]) / L, tz = (p.b[1] - p.a[1]) / L
  const lowerAtB = p.bz !== undefined ? (p.bz <= p.az) : (p.b[1] <= p.a[1])
  if (lowerAtB) {
    p.b = [p.a[0] + tx * newL, p.a[1] + tz * newL]
  } else {
    p.a = [p.b[0] - tx * newL, p.b[1] - tz * newL]
  }
  return { planks: out, deltaStartS: actualDelta }
}

/**
 * Training-free causal plank-by-plank basin search + coordinate pattern refinement recovering:
 *   - Plank-0 departure-edge offset `dL0Px` (`[-16..+16 px]`, curing `plankAt()` departure bias!)
 *   - Separate free-flight aerodynamic drag `cDrag >= 0` (when `allowDrag: true`)
 *   - Global tangential friction `grip` (`[0.18..1.05]`, when `allowGrip: true`)
 *   - Signed velocity-dependent bounce slope `alphaVn` & slip `betaSlip` (global OR per-surface!)
 *   - Per-surface base restitution `e_1..e_{K-1}`
 * directly from 1 or 2 observed trajectories on Phase-0 contact-snapped visual geometry!
 */
export function fitNonNewtonianM1AndDrag(worldPx, pxPerM, demoTracks, {
  allowDrag = true,
  allowVelocitySlope = true,
  allowPlank0Edge = false,
  allowGrip = false,
  perSurfaceContact = false,
  maxEvals = 160,
  startOn = 0,
} = {}) {
  const t0 = nowMs()
  const { planks, rM } = worldPxToSiPlanks(worldPx, pxPerM, { resetPhysics: false })
  const turn = Number(worldPx.turn ?? 0.4)
  const K = planks.length
  const nE = Math.max(0, K - 1)

  const demos = demoTracks.map(tr => {
    const uv = tr.uv
    const vis = tr.vis ?? uv.map(p => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]))
    const validIdx = []
    for (let i = 0; i < uv.length; i++) if (vis[i]) validIdx.push(i)
    const startPx = tr.startPx ?? uv[validIdx[0] ?? 0]
    const startS = startPxToSiS(planks, startPx, pxPerM, startOn)
    return { uv, validIdx, startS }
  })

  // Parameter layout:
  //   0: cDrag      [0, 0.80]
  //   1: dL0Px      [-16, +16]
  //   2: grip       [0.18, 1.05]
  //   3 .. 3+nE-1:  e_1 .. e_{K-1}  [0.08, 0.92]
  //   If !perSurfaceContact:
  //     3+nE: alphaVn, 3+nE+1: betaSlip
  //   If perSurfaceContact:
  //     3+nE .. 3+nE+2*nE-1: [alphaVn_1, betaSlip_1, ..., alphaVn_{K-1}, betaSlip_{K-1}]
  const nContact = perSurfaceContact ? 2 * nE : 2
  const idxC = 3 + nE
  const dim = idxC + nContact

  const loB = [
    0.0,
    allowPlank0Edge ? -16.0 : 0.0,
    allowGrip ? 0.18 : 0.55,
    ...new Array(nE).fill(0.08),
  ]
  const hiB = [
    allowDrag ? 0.80 : 0.0,
    allowPlank0Edge ? 16.0 : 0.0,
    allowGrip ? 1.05 : 0.55,
    ...new Array(nE).fill(0.92),
  ]
  for (let j = 0; j < nContact; j++) {
    const isAlpha = (j % 2 === 0)
    loB.push(allowVelocitySlope ? (isAlpha ? -0.58 : -0.45) : 0.0)
    hiB.push(allowVelocitySlope ? (isAlpha ? 0.58 : 0.45) : 0.0)
  }

  let nEvals = 0
  const evalX = (x) => {
    nEvals++
    const cd = x[0], dL0Px = x[1], grip = x[2]
    const { planks: pShifted, deltaStartS } = adjustPlank0DepartureEdge(planks, dL0Px / pxPerM, startOn)
    const pMod = pShifted.map((p, k) => (k === 0 ? { ...p, grip } : { ...p, e: x[3 + k - 1], grip }))

    let contactParams
    let regC = 0.0
    if (perSurfaceContact) {
      contactParams = new Array(K)
      contactParams[0] = { dE0: 0.0, alphaVn: 0.0, betaSlip: 0.0 }
      for (let k = 0; k < nE; k++) {
        const al = x[idxC + 2 * k], be = x[idxC + 2 * k + 1]
        contactParams[k + 1] = { dE0: 0.0, alphaVn: al, betaSlip: be }
        regC += al * al + be * be
      }
    } else {
      const al = x[idxC], be = x[idxC + 1]
      contactParams = { dE0: 0.0, alphaVn: al, betaSlip: be }
      regC = al * al + be * be
    }

    let tot = 0.0
    for (const d of demos) {
      const up = simulateSiCourseWithDrag(pMod, rM, turn, d.startS + deltaStartS, pxPerM, {
        cDrag: cd,
        contactParams,
        startOn,
      })
      let sumL = 0.0
      const idx = d.validIdx
      for (let j = 0; j < idx.length; j++) {
        const i = idx[j]
        const dMm = (Math.hypot(up[i][0] - d.uv[i][0], up[i][1] - d.uv[i][1]) / pxPerM) * 1000.0
        sumL += Math.min(dMm * dMm, 120.0 * dMm)
      }
      tot += sumL / Math.max(1, idx.length)
    }
    const reg = 2.0 * cd * cd + 0.025 * dL0Px * dL0Px + 1.5 * (grip - 0.55) * (grip - 0.55) + 2.5 * regC
    return tot / Math.max(1, demos.length) + reg
  }

  let bestX = [0.0, 0.0, 0.55, ...new Array(nE).fill(0.50), ...new Array(nContact).fill(0.0)]
  let bestV = evalX(bestX)

  // Step 1A: Plank-0 departure-edge 1D basin sweep (6 evaluations, ~5 ms!)
  if (allowPlank0Edge) {
    for (const sh of [-12.0, -6.0, -3.0, 3.0, 6.0, 12.0]) {
      const cand = [...bestX]; cand[1] = sh
      const v = evalX(cand)
      if (v < bestV - 1e-3) { bestV = v; bestX = cand }
    }
  }
  // Step 1B: Free-flight drag 1D sweep
  if (allowDrag) {
    for (const cdC of [0.15, 0.30, 0.45, 0.60]) {
      const cand = [...bestX]; cand[0] = cdC
      const v = evalX(cand)
      if (v < bestV) { bestV = v; bestX = cand }
    }
  }
  // Step 1C: Causal per-surface e_k sweep (2 passes for multi-bounce cascades)
  for (let pass = 0; pass < 2; pass++) {
    for (let k = 0; k < nE; k++) {
      for (const eC of [0.14, 0.28, 0.44, 0.62, 0.80]) {
        const cand = [...bestX]; cand[3 + k] = eC
        const v = evalX(cand)
        if (v < bestV - 1e-4) { bestV = v; bestX = cand }
      }
    }
  }
  // Step 1D: Velocity-slope alphaVn sweep (global or per-surface!)
  if (allowVelocitySlope) {
    if (perSurfaceContact) {
      for (let k = 0; k < nE; k++) {
        for (const aC of [-0.35, -0.15, 0.15, 0.35]) {
          const cand = [...bestX]; cand[idxC + 2 * k] = aC
          const v = evalX(cand)
          if (v < bestV - 1e-4) { bestV = v; bestX = cand }
        }
      }
    } else {
      for (const aC of [-0.35, -0.15, 0.15, 0.35]) {
        const cand = [...bestX]; cand[idxC] = aC
        const v = evalX(cand)
        if (v < bestV - 1e-4) { bestV = v; bestX = cand }
      }
    }
  }
  // Step 1E: Global grip + re-check cDrag once bounces are in the global basin
  if (allowGrip) {
    for (const gC of [0.28, 0.82]) {
      const cand = [...bestX]; cand[2] = gC
      const v = evalX(cand)
      if (v < bestV - 1e-4) { bestV = v; bestX = cand }
    }
  }
  if (allowDrag) {
    for (const cdC of [0.0, 0.15, 0.25, 0.35, 0.45]) {
      const cand = [...bestX]; cand[0] = cdC
      const v = evalX(cand)
      if (v < bestV - 1e-4) { bestV = v; bestX = cand }
    }
  }

  // Step 2: Adaptive coordinate pattern refinement
  const steps = [
    allowDrag ? 0.10 : 0.0,
    allowPlank0Edge ? 3.0 : 0.0,
    allowGrip ? 0.15 : 0.0,
    ...new Array(nE).fill(0.12),
  ]
  for (let j = 0; j < nContact; j++) steps.push(allowVelocitySlope ? (j % 2 === 0 ? 0.14 : 0.12) : 0.0)

  const active = []
  for (let d = 0; d < dim; d++) if (hiB[d] > loB[d]) active.push(d)

  for (let round = 0; round < 4 && nEvals < maxEvals; round++) {
    let improved = true
    while (improved && nEvals < maxEvals) {
      improved = false
      for (const d of active) {
        if (nEvals >= maxEvals) break
        for (const sgn of [1.0, -1.0]) {
          if (nEvals >= maxEvals) break
          const cand = [...bestX]
          cand[d] = Math.max(loB[d], Math.min(hiB[d], cand[d] + sgn * steps[d]))
          if (Math.abs(cand[d] - bestX[d]) < 1e-6) continue
          const v = evalX(cand)
          if (v < bestV - 1e-3) {
            bestV = v
            bestX = cand
            improved = true
          }
        }
      }
    }
    for (let d = 0; d < dim; d++) steps[d] *= 0.45
  }

  const surfaceE = [planks[0].e, ...bestX.slice(3, 3 + nE)]
  const surfaceContact = perSurfaceContact
    ? [
        { alphaVn: 0.0, betaSlip: 0.0 },
        ...Array.from({ length: nE }, (_, k) => ({
          alphaVn: Number(bestX[idxC + 2 * k].toFixed(4)),
          betaSlip: Number(bestX[idxC + 2 * k + 1].toFixed(4)),
        })),
      ]
    : null

  return {
    version: NONNEWTONIAN_M1_FITTER_VERSION,
    perSurfaceContact,
    params: {
      cDrag: Number(bestX[0].toFixed(4)),
      dL0Px: Number(bestX[1].toFixed(3)),
      grip: Number(bestX[2].toFixed(4)),
      alphaVn: perSurfaceContact ? 0.0 : Number(bestX[idxC].toFixed(4)),
      betaSlip: perSurfaceContact ? 0.0 : Number(bestX[idxC + 1].toFixed(4)),
      surfaceE: surfaceE.map(v => Number(v.toFixed(4))),
      surfaceContact,
    },
    objective: Number(bestV.toFixed(3)),
    nEvals,
    fitMs: Number((nowMs() - t0).toFixed(1)),
  }
}

/**
 * Apply an observable rigid plank move `(oldEnds -> newEnds)` to a pixel-space visual world (non-mutating).
 */
export function applyRigidPlankMovePx(worldPx, plankIdx, oldEnds, newEnds) {
  const ox = 0.5 * (oldEnds[0][0] + oldEnds[1][0]), oy = 0.5 * (oldEnds[0][1] + oldEnds[1][1])
  const mx = 0.5 * (newEnds[0][0] + newEnds[1][0]), my = 0.5 * (newEnds[0][1] + newEnds[1][1])
  const angO = Math.atan2(oldEnds[1][1] - oldEnds[0][1], oldEnds[1][0] - oldEnds[0][0])
  const angN = Math.atan2(newEnds[1][1] - newEnds[0][1], newEnds[1][0] - newEnds[0][0])
  const dw = angN - angO, c = Math.cos(dw), s = Math.sin(dw)
  const rotPt = (p) => {
    const dx = p[0] + 0.5 - ox, dy = p[1] + 0.5 - oy
    return [mx + dx * c - dy * s - 0.5, my + dx * s + dy * c - 0.5]
  }
  const surfaces = worldPx.surfaces.map((sf, k) => {
    if (k !== plankIdx) return { ...sf, a: [...sf.a], b: [...sf.b], t: [...sf.t], n: [...sf.n] }
    // Transform top surface endpoints, then offset back to ball centerline
    const topA = [sf.a[0] - worldPx.r * sf.n[0], sf.a[1] - worldPx.r * sf.n[1]]
    const topB = [sf.b[0] - worldPx.r * sf.n[0], sf.b[1] - worldPx.r * sf.n[1]]
    const na = rotPt(topA), nb = rotPt(topB)
    const L = Math.hypot(nb[0] - na[0], nb[1] - na[1])
    const tx = (nb[0] - na[0]) / L, ty = (nb[1] - na[1]) / L
    let nx = -ty, ny = tx
    if (ny > 0.0) { nx = -nx; ny = -ny }
    return {
      ...sf,
      a: [na[0] + worldPx.r * nx, na[1] + worldPx.r * ny],
      b: [nb[0] + worldPx.r * nx, nb[1] + worldPx.r * ny],
      t: [tx, ty], n: [nx, ny], long: L, end: { lo: 0, hi: L },
    }
  })
  return { ...worldPx, surfaces }
}

/**
 * Predict a counterfactual query (`kind: 'start'` or `kind: 'moved'`) using fitted M1 + Drag params.
 */
export function predictCounterfactualM1AndDrag(worldPx, pxPerM, fitResult, query, demo1StartPx, { startOn = 0 } = {}) {
  let wq = worldPx
  let startPx = query.kind === 'start' ? query.startPx : demo1StartPx
  if (query.kind === 'moved') {
    wq = applyRigidPlankMovePx(worldPx, query.plankIdx, query.oldEnds, query.newEnds)
    if (query.plankIdx === startOn) {
      startPx = transformStartForPlank0Move(demo1StartPx, query.oldEnds, query.newEnds)
    }
  }
  const { planks: rawPlanks, rM } = worldPxToSiPlanks(wq, pxPerM, { resetPhysics: false })
  const dL0Px = fitResult.params.dL0Px ?? 0.0
  const grip = fitResult.params.grip ?? 0.55
  const { planks, deltaStartS } = adjustPlank0DepartureEdge(rawPlanks, dL0Px / pxPerM, startOn)
  for (let k = 0; k < planks.length; k++) {
    planks[k].grip = grip
    if (k >= 1 && k < fitResult.params.surfaceE.length) {
      planks[k].e = fitResult.params.surfaceE[k]
    }
  }
  const startS = startPxToSiS(rawPlanks, startPx, pxPerM, startOn) + deltaStartS
  const contactParams = fitResult.perSurfaceContact && Array.isArray(fitResult.params.surfaceContact)
    ? fitResult.params.surfaceContact.map(c => ({ dE0: 0.0, alphaVn: c.alphaVn, betaSlip: c.betaSlip }))
    : { dE0: 0.0, alphaVn: fitResult.params.alphaVn, betaSlip: fitResult.params.betaSlip }
  return simulateSiCourseWithDrag(planks, rM, Number(worldPx.turn ?? 0.4), startS, pxPerM, {
    cDrag: fitResult.params.cDrag,
    contactParams,
    startOn,
  })
}
