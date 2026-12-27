// Unit tests for Pass 8A browser-loadable `export_production/video_track_stabilizer.mjs`
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { cleanTrackedPoints, estimateFrameShift2D } from './export_production/video_track_stabilizer.mjs'

// 1. Browser-loadability check (zero node:* or process.*)
const src = readFileSync(new URL('./export_production/video_track_stabilizer.mjs', import.meta.url), 'utf8')
const codeLines = src.split('\n').filter(l => !l.trim().startsWith('//')).join('\n')
assert(!codeLines.includes('node:') && !codeLines.includes('process.'), 'Must be 100% browser-loadable')

// 2. Clean parabola passthrough: ZERO smoothing, ZERO dropped points!
const clean = []
for (let i = 0; i < 60; i++) {
  clean.push({ x: 50 + 3.0 * i, y: 40 + 0.5 * i + 0.12 * i * i, r: 8 })
}
const rClean = cleanTrackedPoints(clean)
assert.equal(rClean.stats.frozen_removed, 0)
assert.equal(rClean.stats.spikes_removed, 0)
assert.equal(rClean.stats.smoothed, false)
assert.equal(rClean.stats.valid_out, 60)
for (let i = 0; i < 60; i++) {
  assert.equal(rClean.points[i].x, clean[i].x)
  assert.equal(rClean.points[i].y, clean[i].y)
}

// 3. Frozen frame removal during motion (while PRESERVING genuine held-at-start frames!)
const withFrozen = []
for (let i = 0; i < 10; i++) withFrozen.push({ x: 50, y: 40, r: 8 }) // held at start -> MUST KEEP!
for (let i = 0; i < 50; i++) withFrozen.push({ x: 50 + 3.2 * i, y: 40 + 0.12 * i * i, r: 8 })
withFrozen[25] = { ...withFrozen[24] } // frozen frame during motion -> MUST REMOVE!
withFrozen[40] = { ...withFrozen[39] } // double freeze -> MUST REMOVE BOTH!
withFrozen[41] = { ...withFrozen[39] }
const rFroz = cleanTrackedPoints(withFrozen)
assert.equal(rFroz.stats.frozen_removed, 3, `Expected 3 frozen removed, got ${rFroz.stats.frozen_removed}`)
assert.equal(rFroz.points[25], null)
assert.equal(rFroz.points[40], null)
assert.equal(rFroz.points[41], null)
for (let i = 0; i < 10; i++) assert.ok(rFroz.points[i] !== null, `Held frame ${i} must NOT be dropped!`)

// 4. Isolated single-frame spike rejection
const withSpike = clean.map(p => ({ ...p }))
withSpike[30].x += 45
withSpike[30].y -= 30
const rSpike = cleanTrackedPoints(withSpike)
assert.equal(rSpike.stats.spikes_removed, 1)
assert.equal(rSpike.points[30], null)

// 5. Shaky parabola + sharp bounce cusp preservation: noise reduced AND bounce apex preserved!
const bounce = []
for (let i = 0; i < 60; i++) {
  const y = i <= 30 ? 40 + 0.15 * i * i : 40 + 0.15 * 900 - 4.0 * (i - 30) + 0.15 * (i - 30) ** 2
  const jx = ((i * 7919) % 100 / 100 - 0.5) * 2.4
  const jy = ((i * 6271) % 100 / 100 - 0.5) * 2.4
  bounce.push({ x: 40 + 3.0 * i + (i === 30 ? 0 : jx), y: y + (i === 30 ? 0 : jy), r: 8 })
}
const rShaky = cleanTrackedPoints(bounce)
assert.equal(rShaky.stats.smoothed, true, 'Should trigger jerk-gated smoothing on shaky track')
assert.ok(rShaky.stats.cusps_preserved >= 1, 'Should detect and preserve bounce cusp')
assert.equal(rShaky.points[30].y, bounce[30].y, 'Bounce apex must NOT be smoothed away!')

// 6. estimateFrameShift2D synthetic subpixel test (with a moving ball distractor!)
const W = 128, H = 96
const makeFrame = (sx, sy, bx, by) => {
  const buf = new Uint8ClampedArray(W * H * 4)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = 4 * (y * W + x)
      const u = x - sx, v = y - sy
      // Two textured planks + grid background
      const onPlank = (Math.abs(v - (30 + 0.25 * u)) < 4 && u > 15 && u < 110) ||
                      (Math.abs(v - (68 - 0.2 * u)) < 4 && u > 20 && u < 105)
      let val = onPlank ? 210 : (60 + ((Math.floor(u / 8) + Math.floor(v / 8)) % 2) * 35)
      if (Math.hypot(x - bx, y - by) < 5) val = 250 // moving ball distractor!
      buf[i] = buf[i + 1] = buf[i + 2] = val; buf[i + 3] = 255
    }
  }
  return buf
}
const ref = makeFrame(0, 0, 25, 22)
const cur = makeFrame(3, -2, 85, 60) // +3 px right, -2 px up camera shift + ball moved 70 px!
const est = estimateFrameShift2D(ref, cur, W, H, 6)
assert.ok(Math.abs(est.dx - 3) < 0.6 && Math.abs(est.dy - (-2)) < 0.6, `Bad 2D shift estimate: ${JSON.stringify(est)}`)

console.log('[PASS] test_video_track_stabilizer.mjs: all 6 unit tests passed (clean passthrough, frozen removal, spike rejection, cusp-preserving deshake, 2D shift)!')
