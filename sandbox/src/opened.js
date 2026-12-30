// What to say after a model has been read into things, and which goals to offer. Pure functions, no page.
import { worldAABB } from './preflight.js'
import { ROLL, isRound } from './solids.js'
import { make } from './world.js'

const name = o => 'the ' + o.name.toLowerCase()
const flat = (o, k, S) => o.size[k] > .5 * S[k]

// Something to throw: a ball, if the scene has one.
export function thrower(scene, assets) {
  const round = o => {
    if (o.kind === 'Ball') return true
    const a = assets?.get?.(o.asset)
    return !!(a && (a.round ??= isRound(a)))
  }
  return scene.items.filter(o => o.dynamic && o.mass <= 30 && Math.max(...o.size) <= .7 && round(o)).sort((a, b) => a.pos[1] - b.pos[1])[0] ?? null
}

// Heights at which a vertical line meets the fixed scenery, and how level it is there.
function surfaces(scene, assets, x, z) {
  const out = []
  for (const o of scene.items) {
    const a = !o.dynamic && assets.get(o.asset)
    if (!a || o.rot.some(Boolean) || Math.abs(x - o.pos[0]) > o.size[0] / 2 || Math.abs(z - o.pos[2]) > o.size[2] / 2) continue
    const k = o.size.map((v, i) => v / a.size[i]), v = a.vertices, ix = a.indices, X = (x - o.pos[0]) / k[0] + 1e-7, Z = (z - o.pos[2]) / k[2] + 2e-7
    for (let i = 0; i < ix.length; i += 3) {
      const A = 3 * ix[i], B = 3 * ix[i + 1], C = 3 * ix[i + 2], ax = v[A] - X, az = v[A + 2] - Z, bx = v[B] - X, bz = v[B + 2] - Z, cx = v[C] - X, cz = v[C + 2] - Z
      const p = bx * cz - bz * cx, q = cx * az - cz * ax, r = ax * bz - az * bx, all = p + q + r
      if (!(p >= 0 && q >= 0 && r >= 0 || p <= 0 && q <= 0 && r <= 0) || !all) continue
      // Slope from the triangle's own rise along x and z.
      const e = [v[B] - v[A], v[B + 1] - v[A + 1], v[B + 2] - v[A + 2]], f = [v[C] - v[A], v[C + 1] - v[A + 1], v[C + 2] - v[A + 2]], n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]]
      out.push({ y: o.pos[1] + k[1] * (p * v[A + 1] + q * v[B + 1] + r * v[C + 1]) / all, level: Math.abs(n[1]) / Math.max(1e-30, Math.hypot(...n)) })
    }
  }
  return out.sort((a, b) => b.y - a.y)
}
// A ball on clear floor, for a scene with nothing to throw.
export function ballFor(scene, assets) {
  // Small enough to fit the hollow things in the scene.
  const cups = scene.items.filter(o => o.cavity).map(o => Math.min(1.3 * o.cavity[0] * o.size[0], 1.3 * o.cavity[2] * o.size[2], 1.3 * (.5 - o.cavity[1]) * o.size[1])).filter(v => v >= .04)
  const boxes = scene.items.map(o => ({ o, b: worldAABB(o) })), lo = [0, 1, 2].map(k => Math.min(...boxes.map(x => x.b.min[k]))), hi = [0, 1, 2].map(k => Math.max(...boxes.map(x => x.b.max[k])))
  const S = hi.map((v, k) => v - lo[k]), ground = boxes.filter(({ o }) => flat(o, 0, S) && flat(o, 2, S) && o.size[1] < .15 * Math.max(S[0], S[2]) && !o.dynamic && o.pos[1] < lo[1] + .3 * S[1])
  // And no larger than the things around it: a football is no use on a chess board.
  const movers = boxes.filter(x => x.o.dynamic), sizes = movers.map(m => Math.max(...m.o.size)).sort((a, b) => a - b), usual = Math.max(.05, sizes[sizes.length >> 1] ?? .25)
  const top = Math.max(0, ...ground.map(g => g.b.max[1])), d = Number(Math.min(.2, .8 * usual, ...cups.length ? [Math.max(...cups)] : []).toPrecision(2)), mid = movers.length ? [0, 2].map(k => movers.reduce((n, m) => n + m.o.pos[k], 0) / movers.length) : [(lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2]
  // A hollow scene in one piece has a box around everything, so it cannot count as in the way.
  const solid = boxes.filter(x => !ground.includes(x) && !(flat(x.o, 0, S) && flat(x.o, 2, S)))
  const away = Math.min(1.6, .5 * Math.hypot(S[0], S[2]) + 8 * d)
  let best = null; const spots = []
  for (let i = 0; i <= 24; i++) for (let j = 0; j <= 24; j++) {
    const x = lo[0] - 1 + (S[0] + 2) * i / 24, z = lo[2] - 1 + (S[2] + 2) * j / 24, inside = x > lo[0] + .2 && x < hi[0] - .2 && z > lo[2] + .2 && z < hi[2] - .2
    if (solid.some(({ b }) => x > b.min[0] - d && x < b.max[0] + d && z > b.min[2] - d && z < b.max[2] + d && b.min[1] < top + 2 * d)) continue
    const far = Math.hypot(x - mid[0], z - mid[1]), bad = Math.abs(far - away) + (inside || !ground.length ? 0 : 5)
    if (!best || bad < best.bad) best = { bad, x, z }
    spots.push({ bad, x, z })
  }
  let floor = top
  if (!ground.length && assets) {
    // Hills, caves and houses have no single floor height. Look down from just above the things there.
    const heights = (movers.length ? movers : solid).map(m => m.b.max[1]).sort((a, b) => a - b), from = (heights[heights.length >> 1] ?? hi[1]) + 1
    const place = spots.sort((a, b) => a.bad - b.bad).slice(0, 80).map(s => {
      const under = surfaces(scene, assets, s.x, s.z), n = under.findIndex(h => h.y < from && h.level > .94)
      return n >= 0 && (!n || under[n - 1].y - under[n].y > 3 * d) ? { ...s, y: under[n].y } : null
    }).find(Boolean)
    if (place) { best = place; floor = place.y }
  }
  return best && make('Ball', [best.x, floor + d / 2 + (floor === top ? .001 : .02 * d + .002), best.z], { name: 'Ball', size: [d, d, d], drag: ROLL, mass: Number((.4 * (d / .2) ** 2).toPrecision(2)), bounce: .4 })
}

// Goals this scene can be asked, in the words the goal box reads.
export function ideas(scene, actor) {
  if (!actor) return []
  const out = [], others = scene.items.filter(o => o !== actor), r = Math.max(...actor.size) / 2, seen = new Map()
  for (const o of scene.items) seen.set(o.name.toLowerCase(), (seen.get(o.name.toLowerCase()) ?? 0) + 1)
  const clear = others.filter(o => seen.get(o.name.toLowerCase()) === 1)
  const over = o => scene.items.some(p => p !== o && p.pos[1] > o.pos[1] && [0, 2].every(k => Math.abs(p.pos[k] - o.pos[k]) < (p.size[k] / 2 + o.size[k] / 2) * .7) && p.pos[1] - p.size[1] / 2 < o.pos[1] + o.size[1])
  const cup = clear.filter(o => o.cavity && !over(o) && Math.min(o.cavity[0] * o.size[0], o.cavity[2] * o.size[2]) > r && (.5 - o.cavity[1]) * o.size[1] > 1.05 * r).sort((a, b) => b.size[0] - a.size[0])[0]
  if (cup) out.push('Get ' + name(actor) + ' into ' + name(cup))
  // Nothing can be knocked off the ground it stands on.
  const low = Math.min(...scene.items.map(o => o.pos[1] - o.size[1] / 2)), wide = [0, 2].map(k => Math.max(...scene.items.map(o => o.pos[k] + o.size[k] / 2)) - Math.min(...scene.items.map(o => o.pos[k] - o.size[k] / 2)))
  const ground = b => b.pos[1] - b.size[1] / 2 < low + .02 && b.size[0] > .6 * wide[0] && b.size[2] > .6 * wide[1]
  const on = (a, b) => Math.abs(a.pos[1] - a.size[1] / 2 - b.pos[1] - b.size[1] / 2) < .03 && [0, 2].every(k => Math.abs(a.pos[k] - b.pos[k]) < b.size[k] / 2)
  const pair = clear.filter(a => a.dynamic && a !== cup && a.mass < 6 * actor.mass && !over(a)).flatMap(a => clear.filter(b => b !== a && !ground(b) && on(a, b) && Math.max(...b.size) < 3.5).map(b => [a, b]))[0]
  if (pair) out.push('Knock ' + name(pair[0]) + ' off ' + name(pair[1]))
  const hit = clear.filter(o => o.dynamic && o !== cup && o !== pair?.[0] && o !== pair?.[1]).sort((a, b) => b.mass - a.mass)[0]
  const under = pair && on(actor, pair[1])
  if (hit) out.push(pair && !under ? 'Hit ' + name(hit) + ' without touching ' + name(pair[1]) : 'Hit ' + name(hit))
  return out
}

// What was decided when this scene was read from a model, if it was.
export const foundIn = scene => scene.context?.sources?.findLast(s => s.extensions?.placement?.found)?.extensions.placement.found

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

// Apply what someone knows about their own scene. size: {id, long} sets the longest side of one thing in
// metres, and everything else keeps its proportion to it. things: id -> {dynamic, mass}. Returns a new scene.
export function correct(scene, { size, things = {} } = {}) {
  const next = structuredClone(scene), one = size && next.items.find(o => o.id === size.id), by = one ? size.long / Math.max(...one.size) : 1
  if (!(by > 0 && by < 1e5)) throw Error('Give a size above zero.')
  for (const o of next.items) {
    const t = things[o.id]
    if (by !== 1) {
      o.pos = o.pos.map(v => v * by); o.size = o.size.map(v => v * by)
      o.mass = Math.min(10000, Math.max(.001, o.mass * by ** 3))
    }
    if (!t) continue
    if (t.mass !== undefined) {
      if (!(t.mass > 0 && t.mass <= 10000)) throw Error('The weight of ' + o.name + ' must be above 0 and at most 10,000 kg.')
      o.mass = t.mass
    }
    if (t.dynamic !== undefined && t.dynamic !== o.dynamic) { o.dynamic = t.dynamic; if (o.dynamic) { o.pieces = true; delete o.box } }
  }
  if (next.items.some(o => o.size.some(v => !(v > 0 && v <= 10000)) || o.pos.some(v => Math.abs(v) > 10000))) throw Error('That size makes the scene too large or too small to simulate.')
  const found = foundIn(next)
  if (found) {
    if (by !== 1) Object.assign(found, { unit: found.unit * by, unitName: null, unitFrom: 'the size you gave for ' + one.name, unitSure: true })
    found.held = found.held.filter(h => !next.items.find(o => o.name === h.name)?.dynamic)
  }
  return next
}
