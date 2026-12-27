// node benchmark/film/cuts.mjs TRACKS_FOLDER... > cuts.json. Where the first part of each film ends, and which thing was meant,
// as pictures of the film. Made once from the old tracks and then left alone. blind.mjs reads nothing else from them.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { freePart } from '../../src/video-world.js'

const out = {}
for (const dir of process.argv.slice(2)) for (const f of readdirSync(dir).filter(f => f.endsWith('.json'))) {
  const d = JSON.parse(readFileSync(join(dir, f))), name = f.slice(0, -5), T = d.tracks ?? [d.points], clicked = !!d.tracks || /^double/.test(name)
  try {
    const seen = [Math.max(...T.map(t => t.findIndex(Boolean))), Math.min(Math.min(d.n, 900) - 1, ...T.map(t => t.findLastIndex(Boolean)))], [a, b] = clicked ? seen : freePart(T[0]), cut = Math.floor((a + b) / 2); let click = null
    // Someone points at the things in a picture of the first part: where all are seen and furthest apart, or in the middle of it.
    { let best = null; for (let i = a; i <= cut; i++) { if (T.some(t => !t[i] || t[i].whole === false)) continue; const far = T.length > 1 ? Math.hypot(T[0][i].x - T[1][i].x, T[0][i].y - T[1][i].y) : clicked ? 1 : -Math.abs(i - (a + cut) / 2); if (best === null || far > best) { best = far; click = T.map(t => ({ i, x: Math.round(t[i].x), y: Math.round(t[i].y) })) } } }
    out[name] = { cut, last: b, click }
  } catch (e) { out[name] = { failed: e.message } }
}
console.log('{\n' + Object.entries(out).map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)}`).join(',\n') + '\n}')
