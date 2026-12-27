// Unit tests for Pass 13 browser-loadable `export_production/contact_geometry_snapper.mjs`
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  CONTACT_GEOMETRY_SNAPPER_VERSION,
  snapWorldContactGeometry,
  transformStartForPlank0Move,
} from './export_production/contact_geometry_snapper.mjs'

// 1. Browser-loadable check (zero node:* or process.*)
const src = readFileSync(new URL('./export_production/contact_geometry_snapper.mjs', import.meta.url), 'utf8')
const code = src.split('\n').filter(l => !l.trim().startsWith('//')).join('\n')
assert(!code.includes('node:') && !code.includes('process.'), 'contact_geometry_snapper.mjs must be browser-loadable')
assert.equal(CONTACT_GEOMETRY_SNAPPER_VERSION, '1.1.0')

// 2. Synthetic rolling-down-Plank-0 + bounce-off-Plank-1 test with intentional +1.6 px / -1.9 px visual bias!
const gPx = 1.50 // px/frame^2
const turn = 0.40
const trueDrag0 = 0.025
const ang0 = 18 * Math.PI / 180
const t0 = [Math.cos(ang0), Math.sin(ang0)]
const n0 = [Math.sin(ang0), -Math.cos(ang0)] // upward (ny < 0)
const a0True = [80, 90], L0 = 180
const b0True = [a0True[0] + L0 * t0[0], a0True[1] + L0 * t0[1]]

// Plank 1 below Plank 0 (level at y = 240)
const a1True = [220, 240], b1True = [440, 240], t1 = [1, 0], n1 = [0, -1]

// Generate exact pre-departure rolling trajectory (25 frames) + free-fall + bounce cusp off Plank 1!
const aRoll = (gPx * t0[1] - trueDrag0 * gPx * (-n0[1])) / (1 + turn)
const traj = []
let xExit, yExit, vxExit, vyExit
for (let k = 0; k < 26; k++) {
  const s = 15 + 0.5 * aRoll * k * k
  const x = a0True[0] + s * t0[0], y = a0True[1] + s * t0[1]
  traj.push([x + 0.5, y + 0.5])
  if (k === 25) {
    xExit = x; yExit = y
    const v = aRoll * k
    vxExit = v * t0[0]; vyExit = v * t0[1]
  }
}
// Free fall until hitting y = 240, then bounce with e = 0.55 (arbitrary non-Newtonian or Newtonian!)
let x = xExit, y = yExit, vx = vxExit, vy = vyExit
for (let k = 1; k <= 30; k++) {
  const xn = x + vx, yn = y + vy + 0.5 * gPx
  const vyn = vy + gPx
  if (y <= 240 && yn >= 240) {
    // Exact sub-frame impact at y=240
    const disc = Math.max(0, vy * vy + 2 * gPx * (240 - y))
    const th = (-vy + Math.sqrt(disc)) / gPx
    const vyHit = vy + gPx * th
    const vyOut = -0.55 * vyHit
    const rem = 1 - th
    x = x + vx * th + vx * rem
    y = 240 + vyOut * rem + 0.5 * gPx * rem * rem
    vy = vyOut + gPx * rem
  } else {
    x = xn; y = yn; vy = vyn
  }
  traj.push([x + 0.5, y + 0.5])
}

// Corrupt visual world with +1.6 px normal error on Plank 0 & -1.9 px normal error on Plank 1 + wrong drag 0.01!
const biasedWorld = {
  g: [0, gPx],
  turn,
  surfaces: [
    { a: [a0True[0] + 1.6 * n0[0], a0True[1] + 1.6 * n0[1]], b: [b0True[0] + 1.6 * n0[0], b0True[1] + 1.6 * n0[1]], t: t0, n: n0, long: L0, drag: 0.01, e: 0.5, grip: 0.55 },
    { a: [a1True[0], a1True[1] + 1.9], b: [b1True[0], b1True[1] + 1.9], t: t1, n: n1, long: 220, drag: 0.02, e: 0.5, grip: 0.55 },
  ],
}

const res = snapWorldContactGeometry(biasedWorld, [traj])
assert.equal(res.plank0Snapped, true)
assert.equal(res.plank0DragEstimated, true)
assert.ok(res.snappedSurfaces.includes(0) && res.snappedSurfaces.includes(1), `Expected both planks snapped: ${JSON.stringify(res)}`)
// Check Plank 0 normal error crushed from 1.60 px -> < 0.05 px AND rolling drag recovered within +-0.002!
const s0 = res.world.surfaces[0]
const dn0 = Math.abs((s0.a[0] - a0True[0]) * n0[0] + (s0.a[1] - a0True[1]) * n0[1])
assert.ok(dn0 < 0.05, `Expected Plank 0 dn < 0.05 px, got ${dn0}`)
assert.ok(Math.abs(s0.drag - trueDrag0) < 0.002, `Expected drag_0 ~ ${trueDrag0}, got ${s0.drag}`)
// Check Plank 1 normal error crushed from 1.90 px -> < 0.15 px!
const s1 = res.world.surfaces[1]
const dn1 = Math.abs(s1.a[1] - a1True[1])
assert.ok(dn1 < 0.15, `Expected Plank 1 dn < 0.15 px, got ${dn1}`)
// Per-surface grip must be cleared to null so global grip optimizes cleanly
assert.equal(s0.grip, null)
assert.equal(s1.grip, null)

// 3. Rigid start transform for moved Plank 0 (translation + 90 deg rotation exact check)
const movedS = transformStartForPlank0Move([120, 100], [[100, 100], [200, 100]], [[250, 200], [250, 300]])
assert.ok(Math.hypot(movedS[0] - 250, movedS[1] - 220) < 1e-6, `Bad transformStartForPlank0Move: ${movedS}`)

// 4. Physical-time 30 fps invariance check (decimated 2:1 track with explicit fps: 30!)
const traj30 = traj.filter((_, i) => i % 2 === 0)
const res30 = snapWorldContactGeometry(biasedWorld, [{ uv: traj30, fps: 30 }])
assert.equal(res30.plank0Snapped, true)
assert.equal(res30.plank0DragEstimated, true)
assert.ok(Math.abs(res30.world.surfaces[0].drag - trueDrag0) < 0.004, `30fps drag_0 mismatch: ${res30.world.surfaces[0].drag}`)
const dn1_30 = Math.abs(res30.world.surfaces[1].a[1] - a1True[1])
assert.ok(dn1_30 < 0.25, `30fps Plank 1 dn mismatch: ${dn1_30}`)

console.log(`[PASS] test_contact_geometry_snapper.mjs (v1.1.0): all checks passed (60fps dn0=${dn0.toFixed(3)}px dn1=${dn1.toFixed(3)}px drag0=${s0.drag.toFixed(4)} | 30fps dn1=${dn1_30.toFixed(3)}px drag0=${res30.world.surfaces[0].drag.toFixed(4)})!`)
