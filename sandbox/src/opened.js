// What to say after a model has been read into things, and which goals to offer. Pure functions, no page.
import { worldAABB } from './preflight.js'
import { make } from './world.js'

const name = o => 'the ' + o.name.toLowerCase()
const flat = (o, k, S) => o.size[k] > .5 * S[k]

// Something to throw: a ball if there is one, else a small solid thing.
export function thrower(scene, assets) {
  const can = scene.items.filter(o => o.dynamic && !o.cavity && o.mass <= 30 && Math.max(...o.size) <= .7)
  const round = o => o.kind === 'Ball' || !!assets.get(o.asset)?.round
  return can.sort((a, b) => round(b) - round(a) || a.pos[1] - b.pos[1])[0] ?? null
}

// A ball on clear floor, for a scene with nothing to throw.
export function ballFor(scene) {
  const boxes = scene.items.map(o => ({ o, b: worldAABB(o) })), lo = [0, 1, 2].map(k => Math.min(...boxes.map(x => x.b.min[k]))), hi = [0, 1, 2].map(k => Math.max(...boxes.map(x => x.b.max[k])))
  const S = hi.map((v, k) => v - lo[k]), ground = boxes.filter(({ o }) => flat(o, 0, S) && flat(o, 2, S) && o.size[1] < .15 * Math.max(S[0], S[2]) && !o.dynamic && o.pos[1] < lo[1] + .3 * S[1])
  const top = Math.max(0, ...ground.map(g => g.b.max[1])), d = .2, movers = boxes.filter(x => x.o.dynamic), mid = movers.length ? [0, 2].map(k => movers.reduce((n, m) => n + m.o.pos[k], 0) / movers.length) : [(lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2]
  // A hollow scene in one piece has a box around everything, so it cannot count as in the way.
  const solid = boxes.filter(x => !ground.includes(x) && !(flat(x.o, 0, S) && flat(x.o, 2, S)))
  let best = null
  for (let i = 0; i <= 24; i++) for (let j = 0; j <= 24; j++) {
    const x = lo[0] - 1 + (S[0] + 2) * i / 24, z = lo[2] - 1 + (S[2] + 2) * j / 24, inside = x > lo[0] + .2 && x < hi[0] - .2 && z > lo[2] + .2 && z < hi[2] - .2
    if (solid.some(({ b }) => x > b.min[0] - d && x < b.max[0] + d && z > b.min[2] - d && z < b.max[2] + d && b.min[1] < top + 2 * d)) continue
    const far = Math.hypot(x - mid[0], z - mid[1]), bad = Math.abs(far - 1.6) + (inside || !ground.length ? 0 : 5)
    if (!best || bad < best.bad) best = { bad, x, z }
  }
  return best && make('Ball', [best.x, top + d / 2 + .001, best.z], { name: 'Ball', size: [d, d, d], mass: .4, bounce: .4 })
}

// Goals this scene can be asked, in the words the goal box reads.
export function ideas(scene, actor) {
  if (!actor) return []
  const out = [], others = scene.items.filter(o => o !== actor), r = Math.max(...actor.size) / 2, seen = new Map()
  for (const o of scene.items) seen.set(o.name.toLowerCase(), (seen.get(o.name.toLowerCase()) ?? 0) + 1)
  const clear = others.filter(o => seen.get(o.name.toLowerCase()) === 1)
  const cup = clear.filter(o => o.cavity && Math.min(o.cavity[0] * o.size[0], o.cavity[2] * o.size[2]) > r).sort((a, b) => b.size[0] - a.size[0])[0]
  if (cup) out.push('Get ' + name(actor) + ' into ' + name(cup))
  const on = (a, b) => Math.abs(a.pos[1] - a.size[1] / 2 - b.pos[1] - b.size[1] / 2) < .03 && [0, 2].every(k => Math.abs(a.pos[k] - b.pos[k]) < b.size[k] / 2)
  const pair = clear.filter(a => a.dynamic && a !== cup).flatMap(a => clear.filter(b => b !== a && on(a, b) && Math.max(...b.size) < 3.5).map(b => [a, b]))[0]
  if (pair) out.push('Knock ' + name(pair[0]) + ' off ' + name(pair[1]))
  const hit = clear.filter(o => o.dynamic && o !== cup && o !== pair?.[0] && o !== pair?.[1]).sort((a, b) => b.mass - a.mass)[0]
  if (hit) out.push(pair ? 'Hit ' + name(hit) + ' without touching ' + name(pair[1]) : 'Hit ' + name(hit))
  return out
}

export function report(scene, found) {
  const move = scene.items.filter(o => o.dynamic), held = new Map(found.held.map(h => [h.name, h.why]))
  const list = (a, n = 8) => a.slice(0, n).join(', ') + (a.length > n ? ' and ' + (a.length - n) + ' more' : '')
  const lines = [], count = scene.items.length
  lines.push('I found ' + count + (count === 1 ? ' thing. ' : ' things. ') + (move.length ? (move.length === count ? (count === 1 ? 'It can move.' : 'All of them can move.') : move.length + ' can move: ' + list(move.map(o => o.name)) + '.') : 'Nothing in it can move by itself.'))
  if (held.size) lines.push('Held in place: ' + list([...held].map(([n, why]) => n + ' (' + why + ')'), 5) + '.')
  lines.push(found.unitName ? 'Sizes read as ' + found.unitName + ', going by ' + found.unitFrom + '.' + (found.unitSure ? '' : ' That is a guess, so check a size you know.') : 'Sizes set from ' + found.unitFrom + '.')
  lines.push('Weights are estimates from size and name.')
  return lines
}
