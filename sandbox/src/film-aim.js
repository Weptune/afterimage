// The question the other way round: what would have to change so that it gets to a certain place in the film?
import { alongRail, letGoFor, offRail } from './film-track.js'
import { letGoOnCourse } from './film-course.js'
import { change, predictAll, toPicture } from './video-world.js'

// What may be changed for each kind of film, from the least to the most it can be.
function knobs(v) {
  if (v.kind === 'swing') return [{ key: 'cut', lo: .02, hi: Math.min(v.times.at(-1), 2.2 / v.swings), n: 90 }]
  if (v.kind === 'meet') return [{ key: 'speed', lo: .05, hi: 3, n: 40, log: true }]
  if (v.kind) return null
  return v.straight ? [{ key: 'speed', lo: .05, hi: 3, n: 40, log: true }] : [{ key: 'speed', lo: .25, hi: 3, n: 14, log: true }, { key: 'aim', lo: -70, hi: 70, n: 15 }]
}
// On a slope it goes past every place below it anyway, and on a spring there is only up and down.
export const canAim = v => v.kind !== 'spring' && v.kind !== 'arms' && !(v.straight && Math.abs(v.slope) >= 3)
const at = (k, u) => k.log ? k.lo * (k.hi / k.lo) ** u : k.lo + (k.hi - k.lo) * u

// `spot` is a place in the world, `which` the thing that should get there. Things that roll out have to stop there, the
// others only have to pass. With `time`
// it has to be there at that moment. Returns { changes, off, when, still } for the best way, `off` in metres.
export function reach(v, learned, spot, { which = v.kind === 'meet' ? 1 : 0, seconds = null, time = null } = {}) {
  // Down a ramp there is only one thing to choose: where to let it go. The answer also says how sure it is.
  if (v.kind === 'track') { const { track } = learned, { rail } = track, where = toPicture(v, spot), [far, below] = offRail(rail, where), down = rail.end !== undefined && (below > .8 * rail.r || far > rail.end) ? Math.max(below, .1 * rail.r) : 0, goal = down ? far : alongRail(rail, where), a = letGoFor(track, goal, { down }), px = track.px; return { changes: { at: a.s }, works: a.works, stops: !down, goal, down, beyond: down ? (goal - rail.end) / px : null, answer: a, off: a.works ? 0 : Math.abs(a.reaches - goal) / px, spread: a.spread === null || !a.works ? null : a.spread / px, far: (goal - track.rail.at[track.rail.first]) / px, unseen: a.works && a.s < track.from[0] - .15 * (track.rail.at[track.rail.first] - track.from[0]) } }
  if (v.kind === 'course') { const a = letGoOnCourse(learned.course, toPicture(v, spot), learned.planks ?? {}); return a && { changes: { higher: a.moved }, works: a.works, off: a.off / v.px, answer: a, stops: a.how === 'stops' } }
  const list = canAim(v) ? knobs(v) : null; if (!list) return null
  const stops = v.kind === 'meet' || v.straight && Math.abs(v.slope) < 3, long = seconds ?? (stops ? 12 : v.kind ? 0 : Math.max(2 * v.times.at(-1), 1.5)), here = v.paths?.[which]?.[0] ?? v.path[0], size = v.size
  const run = changes => {
    if (time) { const p = predictAll(v, change(v, learned, changes), [time])[which][0]; return { off: Math.hypot(p[0] - spot[0], stops ? 0 : p[1] - spot[1]), when: time } }
    const end = v.kind === 'swing' ? changes.cut + 1.2 : long, hz = stops ? 20 : 120, times = Array.from({ length: Math.ceil(end * hz) }, (_, i) => (i + 1) / hz), path = predictAll(v, change(v, learned, changes), times)[which]
    if (stops) { const p = path.at(-1); return { off: Math.abs(p[0] - spot[0]), when: times[path.findIndex(q => Math.abs(q[0] - p[0]) < .002)] ?? end } }
    let off = Infinity, when = 0; path.forEach((p, i) => { if (v.kind === 'swing' && times[i] <= changes.cut) return; const a = path[i - 1] ?? p, w = [p[0] - a[0], p[1] - a[1]], l = w[0] ** 2 + w[1] ** 2, u = l ? Math.max(0, Math.min(1, ((spot[0] - a[0]) * w[0] + (spot[1] - a[1]) * w[1]) / l)) : 0, d = Math.hypot(a[0] + u * w[0] - spot[0], a[1] + u * w[1] - spot[1]); if (d < off - 1e-6) { off = d; when = times[i] } }); return { off, when }
  }
  const read = u => Object.fromEntries(list.map((k, i) => [k.key, at(k, u[i])])), far = u => list.reduce((n, k, i) => n + (k.key === 'cut' ? .3 * u[i] : k.log ? Math.abs(Math.log(at(k, u[i]))) : Math.abs(at(k, u[i])) / 45), 0)
  // The nearest miss counts, and among ways that all work the one that changes least.
  const rate = u => { const r = run(read(u)); return { u, ...r, value: Math.max(0, r.off - .1 * size) + .02 * size * far(u) } }
  let pool = []; const grid = (i, u) => { if (i === list.length) return pool.push(rate(u)); for (let k = 0; k < list[i].n; k++) grid(i + 1, [...u, k / (list[i].n - 1)]) }; grid(0, [])
  pool = pool.sort((a, b) => a.value - b.value).slice(0, 5).map(b => { let step = list.map(k => .7 / (k.n - 1)); for (let round = 0; round < 40 && step.some(s => s > 1e-4); round++) { let better = null; for (let i = 0; i < list.length; i++) for (const s of [1, -1]) { const u = [...b.u]; u[i] = Math.max(0, Math.min(1, u[i] + s * step[i])); const r = rate(u); if (r.value < (better ?? b).value - 1e-9) better = r } if (better) b = better; else step = step.map(s => s / 2.5) } return b })
  const best = pool.sort((a, b) => a.value - b.value)[0]
  return { changes: read(best.u), off: best.off, when: best.when, works: best.off < Math.max(.35 * size, .004), stops, moved: Math.hypot(spot[0] - here[0], spot[1] - here[1]) }
}
// In words.
export function sayReach(v, r) {
  if (v.kind === 'track') {
    const cm = x => Number((100 * Math.abs(x)).toFixed(1)).toString() + ' cm', a = r.answer
    if (!r.works && r.down) return r.beyond <= 0 ? 'That is under the table. Click a place beyond its edge.' : a.short ? `It would have to start higher than this ramp shows. From there it would still come down ${cm(r.off)} short of the mark.` : 'That is so near the edge that it always flies past it.'
    if (!r.works) return r.far <= 0 ? 'That is on the ramp. Click a place on the table.' : a.short ? `It would have to start higher than this ramp shows. From there it would still stop ${cm(r.off)} before the mark.` : 'That is so near the ramp that it always rolls past it.'
    return `Let it go ${cm(a.up)} up the ramp, measured along it from its foot to the middle of the ball. That is ${Math.abs(a.moved) < .001 ? 'where it started in this film' : `${cm(a.moved)} ${a.moved > 0 ? 'higher' : 'lower'} than in this film`}. ${r.spread === null ? 'I cannot say how exact that is.' : r.down ? `It should pass within ${cm(r.spread)} of the mark${r.spread < .06 ? `, so a cup that is ${Math.ceil(200 * r.spread + 100 * v.size)} cm wide should catch it` : ''}.` : `It should stop within ${cm(r.spread)} of the mark.`}${r.unseen ? ' It starts higher than anything this film shows, so the ramp has to go on there as it is below.' : ''}`
  }
  if (v.kind === 'course') {
    const cm = x => Number((100 * Math.abs(x)).toFixed(1)).toString() + ' cm', a = r.answer; if (!a.works) return `I found no way to get it there from the first plank. The closest it comes is ${cm(r.off)}.`
    return `Let it go ${cm(a.up)} from the lower end of the first plank, measured along it to the middle of the ball. That is ${Math.abs(a.moved) < .001 ? 'where it started in this film' : `${cm(a.moved)} ${a.moved > 0 ? 'higher' : 'lower'} than in this film`}. ${a.how === 'stops' ? 'It should stop there.' : 'It should come past there.'} ${a.sure === null ? '' : a.sure > .85 ? 'That is fairly sure.' : `Small errors matter here: it would work about ${Math.round(10 * a.sure)} times in 10.`}`
  }
  const { speed, aim, cut } = r.changes, n = (x, d = 2) => Number(x.toFixed(d)).toString(), who = v.kind === 'meet' ? 'Ball 1' : 'It', how = [speed !== undefined && (Math.abs(speed - 1) < .02 ? 'just as fast' : `${n(speed)} times as fast`), aim !== undefined && Math.abs(aim) >= .5 && `aimed ${n(Math.abs(aim), 0)}° ${aim > 0 ? 'higher' : 'lower'}`].filter(Boolean).join(', ')
  const what = cut !== undefined ? `The ${v.count > 1 ? 'first ' : ''}string has to break after ${n(cut)} s` : `${who} has to leave ${how}`
  return r.works ? `${what}.${r.stops ? ` ${v.kind === 'meet' ? 'Ball 2' : 'It'} stops there after ${n(r.when, 1)} s.` : ` It gets there after ${n(r.when, 1)} s.`}${r.when > v.times.at(-1) + .05 ? ' That is later than the end of this film.' : ''}` : `I found no way to get it there. The closest misses by ${n(100 * r.off, 1)} cm. For that, ${what[0].toLowerCase() + what.slice(1)}.`
}
