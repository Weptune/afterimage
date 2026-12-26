// Would it have known? The program gets a film that really ends in the middle: its tracks up to one picture and nothing
// about what follows. From that it decides what kind of motion it is, how large things are and how they move, and says
// where they will be in every later picture. Only then is that compared with what the rest of the film shows.
import { runArms } from './film-arms.js'
import { freePart, kindOf, learnFilm, predictAll, readMotion, toPicture } from './video-world.js'

// Which thing is meant, as places in one picture of the first part: where all are seen and furthest apart, or in the middle.
export function pointAt(tracks, from, cut) {
  let best = null, at = null
  for (let i = from; i <= cut; i++) { if (tracks.some(t => !t[i] || t[i].whole === false)) continue; const far = tracks.length > 1 ? Math.hypot(tracks[0][i].x - tracks[1][i].x, tracks[0][i].y - tracks[1][i].y) : -Math.abs(i - (from + cut) / 2); if (best === null || far > best) { best = far; at = tracks.map(t => ({ i, x: t[i].x, y: t[i].y })) } }
  return at
}
const mean = a => a.reduce((n, v) => n + v, 0) / Math.max(1, a.length)
const ends = tracks => [Math.max(...tracks.map(t => t.findIndex(Boolean))), Math.min(...tracks.map(t => t.findLastIndex(Boolean)))]
// Judged from the path alone, as the app does it when nobody says.
export function judge(tracks) { const seen = ends(tracks); if (seen[0] < 0) return null; const kind = kindOf(tracks, seen); if (kind) return kind; if (tracks.length > 1) return 'meet'; const r = freePart(tracks[0]); return readMotion(tracks[0], r).straight ? 'surface' : 'air' }

// `tracks` must stop at picture `cut`. `until` is the last picture to say something about. `from` is only given if a person
// chose where the film starts. Returns where each thing will be: at(n, i) in pixels, for picture i.
export function foresee(tracks, fps, { cut, until, from = null, on = null, ...options }) {
  if (tracks.some(t => t.length > cut + 1)) throw Error('This is more than the first part of the film.')
  on ??= judge(tracks); if (!on) throw Error('In the first half nothing can be followed.')
  const seen = ends(tracks), start = Math.max(from ?? 0, seen[0]), range = ['swing', 'spring', 'meet', 'arms', 'track', 'course'].includes(on) ? [start, seen[1]] : (([a, b]) => [from === null ? a : Math.max(from, Math.min(a, b - 8)), b])(freePart(from === null ? tracks[0] : tracks[0].map((p, i) => i < from ? null : p)))
  const got = learnFilm(tracks[0], fps, range, { ...options, on, until, others: tracks.slice(1), test: false }), { v } = got
  const first = v.frames[0], end = v.frames.at(-1), pictures = []; for (let i = first + 1; i <= until; i++) pictures.push(i)
  // Time goes on from the last picture that was seen, one step for each picture.
  const when = i => { if (i >= end) return v.times.at(-1) + (i - end) / v.rate; const k = v.frames.findIndex(f => f >= i), a = v.frames[k - 1], b = v.frames[k]; return v.times[k - 1] + (v.times[k] - v.times[k - 1]) * (i - a) / (b - a) }
  const times = pictures.map(when), run = v.kind === 'arms' ? runArms(got.world, times) : predictAll(v, got, times)
  const paths = run.map((path, n) => path.map((p, k) => { const q = toPicture(v, p, times[k], n); return v.kind === 'arms' ? [...q, ...toPicture(v, [p[3], p[4]])] : q }))
  return { on, v, got, cut, until, first, paths, sure: got.arms ? first + Math.round(got.arms.sure * v.rate) : null, at: (n, i) => i <= first ? null : paths[n][i - first - 1] ?? null }
}

// How far off that was. `tracks` is what a tracker sees in the whole film. Pictures in which it sees nothing are counted.
export function compare(f, tracks, last, px = f.v.px) {
  const off = [], rows = []; let ahead = 0, unseen = 0
  tracks.forEach((t, n) => { let before = null, far = 0; for (let i = f.cut + 1; i <= last; i++) { const p = t[i], q = f.at(n, i); if (!p || p.whole === false || !q) { unseen++; continue } const e = Math.hypot(p.x - q[0], p.y - q[1]) / px; off.push(e); rows.push([i, n, e]); if (before) far += Math.hypot(p.x - before.x, p.y - before.y); before = p } ahead = Math.max(ahead, far / px) })
  if (!off.length) return null
  const out = { cut: f.cut, last, mean: mean(off), most: Math.max(...off), end: off.at(-1), ahead, pictures: off.length, unseen, rows }
  if (f.v.kind === 'arms') {
    // For how long it stays within a share of the arms' reach. Between two pictures in which the arm is seen nobody knows.
    const reach = f.got.arms.L + f.got.arms.r, rate = f.v.rate, kept = share => { const k = rows.findIndex(r => r[2] > share * reach); return { until: ((k < 0 ? rows.at(-1)[0] : rows[k][0]) - f.cut) / rate, sureUntil: ((k < 0 ? rows.at(-1)[0] : k ? rows[k - 1][0] : f.cut) - f.cut) / rate, lost: k >= 0 } }
    Object.assign(out, { reach, kept: Object.fromEntries([5, 10, 25].map(s => [s, kept(s / 100)])), left: (last - f.cut) / rate, expected: f.sure === null ? null : Math.max(0, (f.sure - f.cut) / rate) })
  }
  return out
}

// Both together, for the app. `prefix` holds tracks from a tracker that was given only the first part. Without it the
// tracks of the whole film are cut off, and then the tracker at least has seen the rest.
export function tryHalf(tracks, fps, range, { prefix = null, cut = null, trimmed = false, auto = false, on, ...options }) {
  cut ??= Math.floor((range[0] + range[1]) / 2)
  try {
    const f = foresee(prefix ?? tracks.map(t => t.slice(0, cut + 1)), fps, { ...options, on: auto && on !== 'arms' ? null : on, cut, until: tracks[0].length - 1, from: trimmed ? range[0] : null }), c = compare(f, tracks, range[1])
    if (!c) return null; delete c.rows; const { at, ...plain } = f; return { ...plain, ...c, strict: !!prefix }
  } catch (e) { return { cut, failed: e.message } }
}
