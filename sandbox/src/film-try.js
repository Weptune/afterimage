// A prediction that is written down before the real try, and what the film of the try says about it.
import { alongRail, comesTo, getsTo, offRail, placeOff, placeOn } from './film-track.js'

const mid = a => { const s = [...a].sort((p, q) => p - q); return s[s.length >> 1] }, G = 9.81
const hash = async text => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)))].map(b => b.toString(16).padStart(2, '0')).join('')

// Everything needed to judge the try later, in the pixels of the first film (640 wide). `picture` is that film's first picture.
export async function writeDown({ track, answer, goal, down = 0, W, H, picture = null, made = new Date().toISOString() }) {
  const { rail, m, px, size } = track, say = { format: 'afterimage-prediction', version: 1, made, W, H, px, size, rail: { knots: rail.knots, at: rail.at, down: rail.down, lean: rail.lean, first: rail.first, r: rail.r, end: rail.end }, m, goal, down, let_go: answer.s, within: answer.spread, let_go_up_the_ramp_cm: Number((100 * answer.up).toFixed(1)) }
  return { ...JSON.parse(JSON.stringify(say)), id: await hash(JSON.stringify(say)), picture }
}
export async function intact({ id, picture, ...say }) { return say.format === 'afterimage-prediction' && id === await hash(JSON.stringify(say)) }

// `points`: where the ball is in the film of the try, already in the pixels of the first film. When was it let go, where did it stop?
export function readTry({ rail, size, px, down = 0 }, points) {
  let seen = points.map((p, i) => p && { i, s: alongRail(rail, [p.x, p.y]), p }).filter(Boolean); if (seen.length < 12) return null
  const r = size * px / 2, air = down ? seen.map(q => ({ i: q.i, at: offRail(rail, [q.p.x, q.p.y]) })) : []; if (down) { const k = seen.findIndex(q => q.s >= rail.end); if (k > 8) seen = seen.slice(0, k) }
  const last = seen.slice(-6).map(q => q.s), end = mid(last), still = Math.max(...last) - Math.min(...last) < 1.5
  // It may have been carried there first. The start is the last time it was still, or at its highest, before it ran.
  let k = seen.findLastIndex(q => q.s < end - .7 * (end - Math.min(...seen.map(q => q.s)))), low = seen[Math.max(0, k)].s; for (let i = Math.max(0, k); i >= 0; i--) { if (seen[i].s < low) low = seen[i].s; if (seen[i].s > low + .5 * r + 2) break }
  const near = seen.filter(q => Math.abs(q.s - low) < 2.5 && q.i <= seen[Math.max(0, k)].i).map(q => q.s)
  return { from: near.length > 3 ? mid(near) : low, to: down ? passes(air, down, rail.end) : end, still: !down && still, down }
}
// Where a falling ball is once it is `down` below the table. It may vanish in the cup a little before that. Then its curve goes on.
function passes(air, down, edge) {
  const k = air.findIndex((q, j) => j && q.at[0] > edge && q.at[1] >= down && q.i - air[j - 1].i < 4 && air[j - 1].at[1] < down)
  if (k > 0) { const [a, b] = air[k - 1].at, [c, d] = air[k].at; return a + (c - a) * (down - b) / (d - b) }
  const last = air.filter(q => q.at[0] > edge && q.at[1] > .02 * down).slice(-5), [p, q] = [last[0], last.at(-1)]; if (last.length < 4) return null
  const t = q.i - p.i, m = last[last.length >> 1], u = m.i - p.i, g = 2 * ((q.at[1] - p.at[1]) / t - (m.at[1] - p.at[1]) / u) / (t - u), v = (q.at[1] - p.at[1]) / t - g * t / 2; if (!(g > 0)) return null
  const T = (-v + Math.sqrt(v * v + 2 * g * (down - p.at[1]))) / g; return T - t < 6 ? p.at[0] + (q.at[0] - p.at[0]) / t * T : null
}
// Was it right? In metres. `asked` compares with the mark, `given` with where it should have stopped from where it was really let go.
export function judgeTry(promise, points) {
  const got = readTry(promise, points); if (!got) return null
  const { rail, m, px, goal, down = 0, let_go, within } = promise, should = getsTo(rail, m, got.from, down), off = s => placeOff(rail, [s, down])
  if (got.to === null) return { ...got, hand: (let_go - got.from) / px, asked: null, held: false, within: within / px, places: { goal: off(goal), let_go: placeOn(rail, let_go), from: placeOn(rail, got.from), to: null } }
  return { ...got, hand: (let_go - got.from) / px, asked: (got.to - goal) / px, given: (got.to - should) / px, within: within / px, held: Math.abs(got.to - goal) <= within, should, went: (got.to - rail.at[rail.first]) / px, places: { goal: down ? off(goal) : placeOn(rail, goal), let_go: placeOn(rail, let_go), from: placeOn(rail, got.from), to: down ? off(got.to) : placeOn(rail, got.to) } }
}
export function sayTry(j) {
  const cm = v => Math.abs(v) < .0005 ? 'less than a millimetre' : Number((100 * Math.abs(v)).toFixed(1)).toString() + ' cm', hand = Math.abs(j.hand) < .0015 ? 'It was let go right where asked' : `It was let go ${cm(j.hand)} ${j.hand > 0 ? 'higher' : 'lower'} than asked`
  if (j.down && j.asked === null) return `${hand}. I could not see where it came down.`
  return !j.down && !j.still ? `${hand}. It had not stopped yet when the film ended.` : `${hand}, and ${j.down ? 'came down' : 'stopped'} ${Math.abs(j.asked) < .001 ? 'right on the mark' : `${cm(j.asked)} ${j.asked > 0 ? 'past' : j.down ? 'short of' : 'before'} the mark`}. The prediction was: within ${cm(j.within)}. ${j.held ? 'It held.' : 'It did not hold.'}${Math.abs(j.hand) >= .0015 ? ` From where it was really let go, the prediction is off by ${cm(j.given)}.` : ''}`
}
