// A prediction that is written down before the real try, and what the film of the try says about it.
import { alongRail, comesTo, placeOn } from './film-track.js'
import { steadier } from './steady.js'

const mid = a => { const s = [...a].sort((p, q) => p - q); return s[s.length >> 1] }, G = 9.81
const hash = async text => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)))].map(b => b.toString(16).padStart(2, '0')).join('')

// Everything needed to judge the try later, in the pixels of the first film (640 wide). `picture` is that film's first picture.
export async function writeDown({ track, answer, goal, W, H, picture = null, made = new Date().toISOString() }) {
  const { rail, m, px, size } = track, say = { format: 'afterimage-prediction', version: 1, made, W, H, px, size, rail: { knots: rail.knots, at: rail.at, down: rail.down, lean: rail.lean, first: rail.first }, m, goal, let_go: answer.s, within: answer.spread, let_go_up_the_ramp_cm: Number((100 * answer.up).toFixed(1)) }
  return { ...say, id: await hash(JSON.stringify(say)), picture }
}
export async function intact({ id, picture, ...say }) { return say.format === 'afterimage-prediction' && id === await hash(JSON.stringify(say)) }

// The phone was put back almost in the same place. How has the picture moved since? Null when the two pictures have nothing in common.
export function lineUp(was, now, W, H) {
  const m = steadier(was, W, H).move(now, true); if (!m) return null; const k = m[0] ** 2 + m[1] ** 2, grown = Math.sqrt(k)
  return { m, grown, back: p => p && { ...p, x: (m[0] * (p.x - m[2]) + m[1] * (p.y - m[3])) / k, y: (m[0] * (p.y - m[3]) - m[1] * (p.x - m[2])) / k, r: p.r / grown }, to: ([x, y]) => [m[0] * x - m[1] * y + m[2], m[1] * x + m[0] * y + m[3]] }
}

// `points`: where the ball is in the film of the try, already in the pixels of the first film. When was it let go, where did it stop?
export function readTry({ rail, size, px }, points) {
  const seen = points.map((p, i) => p && { i, s: alongRail(rail, [p.x, p.y]), off: 0, p }).filter(Boolean); if (seen.length < 12) return null
  const r = size * px / 2, last = seen.slice(-6).map(q => q.s), end = mid(last), still = Math.max(...last) - Math.min(...last) < 1.5
  // It may have been carried there first. The start is the last time it was still, or at its highest, before it ran.
  let k = seen.findLastIndex(q => q.s < end - .7 * (end - Math.min(...seen.map(q => q.s)))), low = seen[Math.max(0, k)].s; for (let i = Math.max(0, k); i >= 0; i--) { if (seen[i].s < low) low = seen[i].s; if (seen[i].s > low + .5 * r + 2) break }
  const near = seen.filter(q => Math.abs(q.s - low) < 2.5 && q.i <= seen[Math.max(0, k)].i).map(q => q.s)
  return { from: near.length > 3 ? mid(near) : low, to: end, still }
}
// Was it right? In metres. `asked` compares with the mark, `given` with where it should have stopped from where it was really let go.
export function judgeTry(promise, points) {
  const got = readTry(promise, points); if (!got) return null
  const { rail, m, px, goal, let_go, within } = promise, should = comesTo(rail, m, got.from).s
  return { ...got, hand: (let_go - got.from) / px, asked: (got.to - goal) / px, given: (got.to - should) / px, within: within / px, held: Math.abs(got.to - goal) <= within, should, went: (got.to - rail.at[rail.first]) / px, places: { goal: placeOn(rail, goal), let_go: placeOn(rail, let_go), from: placeOn(rail, got.from), to: placeOn(rail, got.to) } }
}
export function sayTry(j) {
  const cm = v => Number((100 * Math.abs(v)).toFixed(1)).toString() + ' cm', hand = Math.abs(j.hand) < .0015 ? 'It was let go right where asked' : `It was let go ${cm(j.hand)} ${j.hand > 0 ? 'higher' : 'lower'} than asked`
  return !j.still ? `${hand}. It had not stopped yet when the film ended.` : `${hand}, and stopped ${Math.abs(j.asked) < .001 ? 'right on the mark' : `${cm(j.asked)} ${j.asked > 0 ? 'past' : 'before'} the mark`}. The prediction was: within ${cm(j.within)}. ${j.held ? 'It held.' : 'It did not hold.'}${Math.abs(j.hand) >= .0015 ? ` From where it was really let go, the prediction is off by ${cm(j.given)}.` : ''}`
}
