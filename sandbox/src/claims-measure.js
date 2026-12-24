// Measures in the built world what the user's sentence asks for. Each result is
// 'matches' (measured and right), 'mismatch' (measured and wrong) or 'unchecked' (not measurable here).
import { worldAABB } from './preflight.js'
import { distXZ, aabbGap, groupAABB, evaluateRelation } from './placements.js'
import { NOUNS, DEVICES, COLOURS, sameNoun, singularize, wordsOf, tokenize } from './claims-read.js'

const MAX_PARTS = 400, deg = 180 / Math.PI
const m2 = x => `${+x.toFixed(2)} m`
const GENERIC = new Set('object body part piece thing item box ball cylinder cone ramp domino block'.split(' '))
const plain = noun => (noun === 'box' ? 'boxes' : /(?:ch|sh|s|x)$/.test(noun) ? noun + 'es' : /[^aeiou]y$/.test(noun) ? noun.slice(0, -1) + 'ies' : noun + 's')

// One physical thing the user would count: a single part, or a whole group such as a table.
function logicalParts(world, spec) {
  const groups = new Set((spec?.groups ?? []).map(g => String(g?.id ?? '')).filter(Boolean)), out = new Map()
  for (const o of world.items.slice(0, MAX_PARTS)) {
    const dot = o.id.indexOf('.'), head = dot > 0 ? o.id.slice(0, dot) : ''
    const id = groups.has(head) ? head : o.id
    if (!out.has(id)) out.set(id, { id, bodies: [], openings: [] })
    out.get(id).bodies.push(o)
  }
  return out
}

export function makeContext(world, actor, spec) {
  const openings = (world.context?.extensions?.apertures ?? []).filter(a => a.valid !== false)
  const sys = { joints: [], fields: [], agents: [], ...(world.systems ?? {}) }
  const useOf = new Map((spec?.groups ?? []).map(g => [String(g?.id ?? ''), [...wordsOf(g?.use), ...wordsOf(g?.name), ...wordsOf(g?.id)]]))
  return { world, items: world.items.slice(0, MAX_PARTS), actor, openings, sys, useOf, things: logicalParts(world, spec), spec }
}

// Words the user sees on a part, plus its id.
function nameWords(ctx, thing) {
  const w = new Set(ctx.useOf.get(thing.id) ?? [])
  for (const o of thing.bodies) for (const x of [...wordsOf(o.name), ...wordsOf(o.id)]) w.add(x)
  for (const a of thing.openings) for (const x of [...wordsOf(a.name), ...wordsOf(a.kind), ...wordsOf(a.id)]) w.add(x)
  return w
}
const fits = (ctx, thing, noun) => [...nameWords(ctx, thing)].some(w => sameNoun(w, noun))
// "Ledge post" is a post, not a ledge.
const headNoun = x => { const w = wordsOf(x.bodies[0]?.name); return w.findLast(v => NOUNS.has(v)) ?? w.findLast(v => v.length > 2) }
const drawnAs = (thing, noun) => thing.bodies.length === 1 && NOUNS.get(noun)?.kinds.length === 1 && NOUNS.get(noun).kinds[0] === thing.bodies[0].kind

// Turn part references from a claim into things. A claim may only say which parts, so nothing else is read from it.
export function resolveParts(ctx, refs) {
  const things = [], missing = []
  for (const ref of (Array.isArray(refs) ? refs : refs == null ? [] : [refs]).slice(0, 100)) {
    const key = String(ref ?? '').trim().slice(0, 80), low = key.toLowerCase()
    if (!key || low === 'floor' || low === 'ground') continue
    if (low === 'actor' && ctx.actor) { things.push(ctx.things.get(ctx.actor.id) ?? { id: ctx.actor.id, bodies: [ctx.actor], openings: [] }); continue }
    const body = ctx.items.find(o => o.id === key)
    if (body) { things.push(ctx.things.get(key) ?? { id: key, bodies: [body], openings: [] }); continue }
    const opening = ctx.openings.find(a => a.id === key || a.name?.toLowerCase() === low)
    const grouped = ctx.items.filter(o => o.id.startsWith(key + '.'))
    if (grouped.length) { things.push({ id: key, bodies: grouped, openings: ctx.openings.filter(a => a.id.startsWith(key + '.')) }); continue }
    if (opening) { things.push({ id: opening.id, bodies: [], openings: [opening] }); continue }
    const listed = ctx.items.filter(o => o.id.startsWith(key + '_') || o.name?.toLowerCase() === low)
    if (listed.length) things.push(...listed.map(o => ({ id: o.id, bodies: [o], openings: [] })))
    else missing.push(key)
  }
  const seen = new Set()
  return { things: things.filter(x => !seen.has(x.id) && seen.add(x.id)), missing }
}

// Where the words of a claim sit in the sentence, by comparing words. No patterns are built from user text.
export function findPhrase(tokens, phrase) {
  const want = tokenize(String(phrase ?? '').slice(0, 400)).filter(x => /[a-z0-9]/.test(x.t)), have = tokens.map((x, i) => ({ ...x, i })).filter(x => /[a-z0-9]/.test(x.t)), out = []
  if (!want.length) return out
  for (let i = 0; i + want.length <= have.length && out.length < 8; i++) {
    let n = 0
    while (n < want.length && have[i + n].t === want[n].t) n++
    if (n === want.length) out.push([have[i].i, have[i + n - 1].i + 1])
  }
  return out
}

// Decide which built things each object in the sentence refers to.
export function bindMentions(ctx, read, claims) {
  const notes = [], bound = read.mentions.map(() => null)
  const sorted = claims.map(c => ({ c, spans: findPhrase(read.tokens, c.phrase), parts: resolveParts(ctx, c.parts), of: resolveParts(ctx, c.of) }))
    .filter(x => x.spans.length).sort((a, b) => (a.spans[0][1] - a.spans[0][0]) - (b.spans[0][1] - b.spans[0][0]))
  for (const m of read.mentions) if (m.tail) {
    const named = [...ctx.things.values()].some(x => nameWords(ctx, x).has(m.tail.word))
    if (named) m.noun = m.tail.word
    else read.unread.push(m.tail)
  }
  for (const m of read.mentions) {
    for (const { c, spans, parts, of } of sorted) {
      const span = spans.find(([a, b]) => m.at >= a && m.at < b)
      if (!span) continue
      m.claimed = true
      const inside = read.mentions.filter(q => q.at >= span[0] && q.at < span[1])
      const pool = inside.length > 1 ? [...parts.things, ...of.things] : parts.things
      let pick = pool.filter(x => fits(ctx, x, m.noun))
      // A phrase about one object: every listed part counts, so an unrelated one shows up as wrong.
      if (inside.length === 1) pick = pool
      else if (!pick.length && inside[0] === m) pick = parts.things.filter(x => !inside.some(q => q !== m && fits(ctx, x, q.noun)))
      if (c.opening !== undefined && !pick.length && NOUNS.get(m.noun)?.open) pick = ctx.openings.filter(a => a.kind === m.noun || wordsOf(a.name).includes(m.noun)).map(a => ({ id: a.id, bodies: [], openings: [a] }))
      if (!pick.length) continue
      // A room or a hoop is many parts, so the claim that lists the most of it counts.
      const size = l => l.reduce((n, x) => n + x.bodies.length, 0)
      if (!bound[m.index] || size(pick) > size(bound[m.index])) bound[m.index] = pick
      if (!NOUNS.get(m.noun)?.many) break
    }
  }
  // "A wall made of 9 bricks" is its bricks.
  for (const m of read.mentions) if (m.madeOf && bound[m.madeOf.index] && !(bound[m.index]?.length > 1)) bound[m.index] = bound[m.madeOf.index]
  // No claim named it: look for a part with that name.
  for (const m of read.mentions) if (!bound[m.index]) {
    const taken = new Set(bound.flatMap(b => (b ?? []).map(x => x.id)))
    let found = [...ctx.things.values()].filter(x => !taken.has(x.id) && fits(ctx, x, m.noun))
    const exact = found.filter(x => nameWords(ctx, x).has(m.noun))
    if (exact.length) found = exact
    if (!found.length) found = ctx.openings.filter(a => sameNoun(a.kind, m.noun) || wordsOf(a.name).some(w => sameNoun(w, m.noun))).map(a => ({ id: a.id, bodies: [], openings: [a] }))
    if (found.length) { bound[m.index] = m.count.n === 1 && found.length > 1 && !NOUNS.get(m.noun)?.many ? found.slice(0, 1) : found; m.found = true }
  }
  return { bound, notes }
}

// ---- measurements of one body ----
const RAD = Math.PI / 180
function upTilt(o) { // angle between the part's own up axis and straight up
  const [x, , z] = o.rot ?? [0, 0, 0]
  const c = Math.cos(x * RAD) * Math.cos(z * RAD)
  return Math.acos(Math.max(-1, Math.min(1, Math.abs(c)))) * deg
}
function slopeOf(o) {
  const tilt = upTilt(o)
  return o.kind === 'Ramp' ? (tilt < 1 ? Math.atan2(o.size[1], o.size[0]) * deg : null) : tilt
}
const close = (a, b, rel = .05, abs = .02) => Math.abs(a - b) <= Math.max(abs, Math.abs(b) * rel) + 1e-9
const boxOf = things => groupAABB(things.flatMap(x => x.bodies))
const spanOf = (bb, k) => bb.max[k] - bb.min[k]
const lowest = o => worldAABB(o).min[1]
function hueWord(hex) {
  const [r, g, b] = (/^#[0-9a-f]{6}$/i.test(hex ?? '') ? hex : '#797c86').slice(1).match(/../g).map(s => parseInt(s, 16))
  const max = Math.max(r, g, b), d = max - Math.min(r, g, b)
  if (d < 30) return [max < 75 ? 'black' : max > 205 ? 'white' : 'gray']
  const h = ((max === r ? (g - b) / d : max === g ? 2 + (b - r) / d : 4 + (r - g) / d) * 60 + 360) % 360
  const name = v => { const x = (v + 360) % 360; return x < 13 || x >= 345 ? 'red' : x < 41 ? 'orange' : x < 68 ? 'yellow' : x < 160 ? 'green' : x < 190 ? 'teal' : x < 254 ? 'blue' : x < 295 ? 'purple' : 'pink' }
  return [...new Set([name(h), name(h - 6), name(h + 6)])]
}
// The surface under a point, or null. Ramps are read along their slope.
function gapUnder(ctx, o, among = null) {
  const bb = worldAABB(o), bottom = bb.min[1], half = [(bb.max[0] - bb.min[0]) / 2, 0, (bb.max[2] - bb.min[2]) / 2]
  let best = ctx.world.floor === false ? Infinity : bottom
  for (const p of among ?? ctx.items) {
    if (p === o) continue
    const q = worldAABB(p)
    if (o.pos[0] < q.min[0] - half[0] * .9 || o.pos[0] > q.max[0] + half[0] * .9 || o.pos[2] < q.min[2] - half[2] * .9 || o.pos[2] > q.max[2] + half[2] * .9) continue
    let top = q.max[1]
    if (p.kind === 'Ramp' && upTilt(p) < 1) {
      const yaw = (p.rot?.[1] ?? 0) * RAD, dx = o.pos[0] - p.pos[0], dz = o.pos[2] - p.pos[2], local = dx * Math.cos(yaw) - dz * Math.sin(yaw)
      top = q.min[1] + p.size[1] * Math.max(0, Math.min(1, .5 - local / p.size[0]))
    } else if (upTilt(p) > 5) { if (aabbGap(bb, q) < .03) return 0; continue }
    if (top <= bottom + .06 + (p.kind === 'Ramp' ? .3 : 0)) best = Math.min(best, Math.max(0, bottom - top))
  }
  return best
}
const jointsOf = (ctx, things) => { const ids = new Set(things.flatMap(x => x.bodies.map(o => o.id))); return ctx.sys.joints.filter(j => ids.has(j.a) || ids.has(j.b)) }

// ---- the full list of results ----
export function measureSentence(ctx, read, claims, { goalText = '', assumptions = [] } = {}) {
  const rows = [], { bound } = bindMentions(ctx, read, claims)
  const row = (kind, at, status, detail, more = {}) => rows.push({ kind, text: at.text, start: at.start, end: at.end, from: at.from, to: at.to, status, detail, parts: [], ...more })
  const judge = (kind, at, ok, good, bad, more) => row(kind, at, ok ? 'matches' : 'mismatch', ok ? good : bad, more)
  const things = m => (m ? bound[m.index] ?? [] : []), bodies = m => things(m).flatMap(x => x.bodies)
  const ids = m => things(m).flatMap(x => x.bodies.map(o => o.id))
  const relWords = new Set(read.relations.map(r => r.rel))
  const has = (m, word) => m.facts.some(f => f.word === word)
  const mover = o => ctx.sys.agents.some(a => a.body === o.id) || (o.vel ?? []).some(v => Math.abs(v) > .05) || (o.spin ?? []).some(v => Math.abs(v) > .05)
  const devices = JSON.stringify(Object.entries(ctx.sys).filter(([, v]) => Array.isArray(v) && v.length).map(([key, v]) => [key, v.map(x => x?.type)])).toLowerCase()

  for (const m of read.mentions) {
    const info = NOUNS.get(m.noun), list = things(m), all = bodies(m), p = { parts: ids(m) }
    if (!list.length) {
      if (DEVICES.has(m.noun) && DEVICES.get(m.noun).test(devices)) row('object', m, 'matches', `the scene has a working ${m.noun}`)
      else if ((!info && (m.claimed || m.after)) || /^(?:hole|gap|crack|notch)$/.test(m.noun)) row('object', m, 'unchecked', `Afterimage does not know how to measure "${m.noun}"`)
      else row('object', m, 'mismatch', `nothing in the scene is a ${m.noun}`)
      continue
    }
    m.ok = true
    // How many. Each part counts once, and a copy in the same place does not count.
    const many = info?.many || m.madeOf || (!info && !DEVICES.has(m.noun) && m.claimed && m.count.n === 1 && bodies(m).length > 1) || (info && (info.wall || /platform|stage/.test(m.noun)) && m.count.n === 1 && list.length > 1 && oneSolid(bodies(m))), solid = list.filter(x => x.bodies.length)
    const distinct = solid.filter((x, i) => !solid.slice(0, i).some(y => { const a = boxOf([x]), b = boxOf([y]); return Math.hypot(...a.center.map((v, k) => v - b.center[k])) < .25 * Math.min(...[0, 1, 2].map(k => Math.min(spanOf(a, k), spanOf(b, k)))) + .005 }))
    const right = distinct.filter(x => fits(ctx, x, m.noun) || drawnAs(x, m.noun) || !NOUNS.has([...nameWords(ctx, x)].find(w => NOUNS.has(w) && !GENERIC.has(w)) ?? ''))
    const same = [...ctx.things.values()].filter(x => !list.some(y => y.id === x.id || y.bodies.some(o => x.bodies.includes(o))) && (headNoun(x) === m.noun || (m.noun === 'ball' && x.bodies[0]?.kind === 'Ball' && x.bodies.length === 1))
      && !read.mentions.some(q => q !== m && things(q).some(y => y.id === x.id || y.bodies.some(o => x.bodies.includes(o)))))
    const extra = many ? [] : same.filter(x => x.bodies[0] !== ctx.actor)
    const twin = read.mentions.find(q => q.index < m.index && sameNoun(q.noun, m.noun) && things(q).some(y => list.some(x => x.id === y.id)))
    const { n, min } = m.count, found = right.length + extra.length
    if (twin && !(info?.many || NOUNS.get(twin.noun)?.many)) row('count', m, 'mismatch', `"${twin.text}" and "${m.text}" are the same part`, p)
    else if (many && n === 1) row('count', m, 'matches', solid.length ? `built from ${all.length} part${all.length === 1 ? '' : 's'}` : 'opening found', p)
    else if (!solid.length) row('count', m, n == null || list.length === n ? 'matches' : 'mismatch', `${list.length} opening${list.length === 1 ? '' : 's'}`, p)
    else if (many && n > 1 && (found > n || info?.hollow)) row('count', m, 'unchecked', `${found} parts, so Afterimage cannot tell where one ${m.noun} ends`, p)
    else if ((!info && n == null && found) || (n === 1 && info?.flat && found > 1 && all.every(o => !o.dynamic) && m.claimed && list.length > 1 && !extra.length)) row('count', m, 'unchecked', `${found} separate part${found === 1 ? '' : 's'}, so Afterimage cannot tell if this is what "${m.text}" means`, p)
    else {
      const want = n ?? `at least ${min}`, ok = n != null ? found === n : found >= min
      const dup = solid.length - distinct.length
      judge('count', m, ok, `${found} found`, `expected ${want}, found ${found}${dup ? ` (${dup} more in the same place)` : ''}`, { ...p, measured: found, wanted: want })
    }
    const actorExtra = same.find(x => x.bodies[0] === ctx.actor)
    if (!many && actorExtra && n > 1) row('count', m, 'unchecked', `the launch object "${ctx.actor.name}" is one more ${m.noun}`, p)

    // Is each part drawn as something this word can mean?
    const wrongName = distinct.filter(x => !right.includes(x))
    const names = [...new Set(wrongName.flatMap(x => x.bodies.map(o => o.name)))].slice(0, 3).join(', ')
    if (wrongName.length && !m.madeOf && !(many && all.length > 1)) row('object', m, 'mismatch', `the part shown is "${names}", which does not match "${m.noun}"`, p)
    if (m.madeOf) row('shape', m, 'unchecked', `Afterimage does not check what the pieces look like together`, p)
    else if (info && all.length) {
      const single = !many || all.length === 1 || (m.count.n !== 1 && list.every(x => x.bodies.length < 2))
      const badKind = single ? all.filter(o => !info.kinds.includes(o.kind)) : []
      const bigs = single ? all.map(o => Math.max(...o.size)) : [Math.max(...[0, 1, 2].map(k => spanOf(boxOf(list), k)))]
      if (badKind.length) row('shape', m, 'mismatch', `"${badKind[0].name}" is drawn as a ${badKind[0].kind.toLowerCase()}, not as a ${m.noun}`, p)
      else if (bigs.some(v => v < info.min - .001 || v > info.max)) row('shape', m, 'mismatch', `${m2(bigs.find(v => v < info.min - .001 || v > info.max))} across is not a believable size for a ${m.noun}`, p)
      else if (info.wall && single && all.some(o => spanOf(worldAABB(o), 1) < .3)) row('shape', m, 'mismatch', `only ${m2(Math.min(...all.map(o => spanOf(worldAABB(o), 1))))} high, too low for a ${m.noun}`, p)
      else if (info.upright && single && all.some(o => o.size[1] < 1.15 * Math.min(o.size[0], o.size[2]))) row('shape', m, 'mismatch', `not taller than it is wide, so not a standing ${m.noun}`, p)
      else if (info.long && all.length === 1 && Math.max(...all[0].size) < 2.2 * [...all[0].size].sort((a, b) => a - b)[1] && !/ledge|shelf/.test(m.noun)) row('shape', m, 'unchecked', `not much longer than it is wide`, p)
      else if (info.level && all.length === 1 && (upTilt(all[0]) > 3 || Math.max(all[0].size[0], all[0].size[2]) < 4 * all[0].size[1])) row('shape', m, 'mismatch', `not flat and level, so not a ${m.noun}`, p)
      else wholeShape(m, info, list, all, p)
      if (!many && all.length > 1 && !m.facts.some(f => f.kind === 'compare' || f.word === 'different') && Math.max(...bigs) > 1.8 * Math.min(...bigs)) row('shape', m, 'unchecked', `their sizes differ a lot (${m2(Math.min(...bigs))} to ${m2(Math.max(...bigs))})`, p)
    } else if (all.length && !DEVICES.has(m.noun)) row('shape', m, 'unchecked', `Afterimage cannot tell whether a ${[...new Set(all.map(o => o.kind.toLowerCase()))].join(' and ')} looks like a ${m.noun}`, p)
    if (info?.joint && !jointsOf(ctx, list).length) row('behaviour', m, 'mismatch', `nothing in this ${m.noun} can turn: it has no joint`, p)
    if (info?.springy) judge('behaviour', m, all.some(o => Math.max(o.size[0], o.size[2]) >= .6) && (all.some(o => o.bounce >= .6) || ctx.sys.fields.some(f => f.enabled !== false && f.acceleration?.[1] > 9.81 && over(f.center, f.size, boxOf(list)))), 'bounces', `it does not bounce (bounciness ${Math.max(0, ...all.map(o => o.bounce ?? 0))})`, p)
    if (DEVICES.has(m.noun) && all.length) {
      if (DEVICES.get(m.noun).test(devices)) row('behaviour', m, 'matches', `the scene has a working ${m.noun}`, p)
      else row('behaviour', m, jointsOf(ctx, list).length ? 'unchecked' : 'mismatch', jointsOf(ctx, list).length ? `held by a joint, but Afterimage cannot check that it works like a ${m.noun}` : `only a plain ${all[0].kind.toLowerCase()} with this name: nothing works like a ${m.noun}`, p)
    }
    if (m.arrange) arrangement(m, distinct.map(x => x.bodies[0]), p)
    for (const f of m.facts) fact(m, f, list, all, p)
    restingCheck(m, all, p)
  }

  // Several fixed parts that all touch, such as a wall around a window.
  function oneSolid(all) {
    const rest = new Set(all.slice(1)), queue = all.slice(0, 1)
    while (queue.length) { const bb = worldAABB(queue.pop()); for (const o of rest) if (aabbGap(bb, worldAABB(o)) < .02) { rest.delete(o); queue.push(o) } }
    return !rest.size && all.every(o => !o.dynamic)
  }
  // Parts of a compound object. Only tables and stairs can be judged as a whole.
  function wholeShape(m, info, list, all, p) {
    if (all.length < 2) { if ((info.open || info.hollow) && !list.some(x => x.openings.length) && !openingFor(m, all)) row('shape', m, info.open ? 'mismatch' : 'unchecked', info.open ? `there is no opening in this ${m.noun}` : `one solid part, so Afterimage cannot check that anything fits in this ${m.noun}`, p); return }
    if (!info.many && !oneSolid(all)) return
    if (m.count.n !== 1 && list.every(x => x.bodies.length < 2)) return
    if (info.steps) {
      const s = all.map(o => ({ o, bb: worldAABB(o) })).sort((a, b) => a.bb.max[1] - b.bb.max[1])
      const ok = s.length > 2 && s.every((x, i) => !i || (x.bb.max[1] - s[i - 1].bb.max[1] > .03 && x.bb.max[1] - s[i - 1].bb.max[1] < 1.2 * (s[1].bb.max[1] - s[0].bb.max[1]) + .02 && aabbGap(x.bb, s[i - 1].bb) < .05)) && s.every(x => gapUnder(ctx, x.o) < .05) && Math.max(...all.map(o => o.pos[2])) - Math.min(...all.map(o => o.pos[2])) < .1 + (Math.max(...all.map(o => o.pos[0])) - Math.min(...all.map(o => o.pos[0])) < .1 ? 99 : 0)
      return judge('shape', m, ok, `${s.length} even steps`, 'the steps do not rise evenly in one line', p)
    }
    // A surface with rims or rails: the largest part must be flat and level.
    const game = m.words.some(w => /^(?:pool|pinball|snooker|billiard|hockey|tennis)$/.test(w)), low = all.filter(o => o.pos[1] < Math.max(...all.map(q => q.pos[1])))
    if (info.level || (game && low.length)) {
      const top = all.reduce((a, b) => a.size[0] * a.size[2] >= b.size[0] * b.size[2] ? a : b), held = standing(), up = all.filter(o => !o.dynamic && !held.has(o))
      if (m.noun === 'bridge') return row('shape', m, up.length ? 'mismatch' : 'unchecked', up.length ? `"${up[0].name}" hangs in the air` : 'Afterimage does not measure how the pieces of a bridge meet', p)
      return judge('shape', m, !up.length && upTilt(top) < 3 && Math.max(top.size[0], top.size[2]) > 4 * top.size[1], 'a level surface with its edges', up.length ? `"${up[0].name}" hangs in the air` : 'it has no flat, level surface', p)
    }
    if (m.noun === 'table' || m.noun === 'desk') {
      const top = all.reduce((a, b) => a.size[0] * a.size[2] >= b.size[0] * b.size[2] ? a : b), legs = all.filter(o => o !== top)
      if (legs.length) {
        const good = legs.filter(o => { const a = worldAABB(o), t = worldAABB(top); return gapUnder(ctx, o) < .05 && Math.abs(a.max[1] - t.min[1]) < .05 && o.pos[0] > t.min[0] && o.pos[0] < t.max[0] && o.pos[2] > t.min[2] && o.pos[2] < t.max[2] })
        const holds = good.length === legs.length && (holdsUp(top, legs) || legs.some(o => distXZ(o.pos, top.pos) < .15 * Math.max(...top.size))) && spanOf(worldAABB(top), 1) < .4 * Math.max(...top.size)
        return judge('shape', m, holds, `a top on ${legs.length} leg${legs.length === 1 ? '' : 's'}`, `the table top is not held up by all its legs (${good.length} of ${legs.length} stand under it)`, p)
      }
    }
    // Every fixed part must stand on something, through other parts if need be.
    const held = standing(), up = all.filter(o => !o.dynamic && !held.has(o))
    if (up.length) return row('shape', m, 'mismatch', `"${up[0].name}" is part of the ${m.noun} but hangs in the air`, p)
    const hole = list.flatMap(x => x.openings)[0] ?? openingFor(m, all)
    if (info.open) {
      if (!hole) return row('shape', m, 'mismatch', `there is no opening in this ${m.noun}`, p)
      const open = missingSides(hole, ctx.items)
      return judge('shape', m, !open.length, 'the opening has a frame on every side it needs', `the opening has nothing on its ${open.join(' and ')}`, p)
    }
    if (/^(?:room|house|arena|bucket|bin|container|pen|cage)$/.test(m.noun)) {
      const gaps = openWalls(all)
      return judge('shape', m, !gaps, 'closed on all four sides', `${gaps} of its four sides ${gaps === 1 ? 'is' : 'are'} open`, p)
    }
    if (info.joint) {
      const free = all.filter(o => o.dynamic), j = jointsOf(ctx, list)
      if (free.length && j.length) return row('shape', m, 'matches', 'a moving part on a joint, and a frame that stands', p)
    }
    if (info.springy) {
      const pad = all.reduce((x, y) => x.pos[1] >= y.pos[1] ? x : y), rest = all.filter(o => o !== pad)
      return judge('shape', m, rest.some(o => evaluateRelation('on', [pad], [o], []).ok) && Math.max(pad.size[0], pad.size[2]) >= .6, 'a pad on a frame', 'the pad is not on its frame', p)
    }
    const names = [...new Set(all.map(o => o.name))]
    row('shape', m, 'unchecked', `Afterimage cannot tell whether ${names.slice(0, 3).join(', ')}${names.length > 3 ? ' and more' : ''} together look like a ${m.noun}`, p)
  }
  // Is the middle of the top inside the legs, seen from above?
  function holdsUp(top, legs) {
    const turn = legs.map(o => Math.atan2(o.pos[2] - top.pos[2], o.pos[0] - top.pos[0]) * deg).sort((x, y) => x - y)
    return legs.length > 2 && Math.max(...turn.map((x, i) => (turn[(i + 1) % turn.length] - x + 360) % 360)) < 175
  }
  // Fixed parts that reach the floor through parts that touch.
  function standing() {
    if (standing.set) return standing.set
    const rest = new Set(ctx.items.filter(o => !o.dynamic)), queue = [...rest].filter(o => ctx.world.floor !== false && lowest(o) < .06)
    const set = standing.set = new Set(queue)
    for (const o of queue) rest.delete(o)
    while (queue.length) { const bb = worldAABB(queue.pop()); for (const o of rest) if (aabbGap(bb, worldAABB(o)) < .1) { rest.delete(o); set.add(o); queue.push(o) } }
    return set
  }
  // Sides of an opening with no part next to them. Below a doorway the floor will do.
  function missingSides(a, items) {
    const axis = a.axis ?? 0, lo = [a.xMin, a.yMin, a.zMin], hi = [a.xMax, a.yMax, a.zMax], mid = lo.map((v, k) => (v + hi[k]) / 2), out = [], boxes = items.map(worldAABB)
    if (axis !== 1 || hi[1] - lo[1] < .6) mid[axis] = a.plane ?? mid[axis]
    const solid = pt => boxes.some(b => [0, 1, 2].every(k => pt[k] >= b.min[k] - .12 && pt[k] <= b.max[k] + .12))
    const names = [['one end', 'the other end'], ['underside', 'top'], ['left', 'right']]
    for (const k of [0, 1, 2]) if (k !== axis) for (const side of [0, 1]) {
      if (k === 1 && !side && lo[1] < .15) continue
      const need = [-.35, 0, .35].map(f => { const pt = [...mid]; pt[k] = side ? hi[k] + .1 : lo[k] - .1; const other = [0, 1, 2].find(q => q !== k && q !== axis); pt[other] = mid[other] + f * (hi[other] - lo[other]); return pt })
      if (axis !== 1 && hi[axis] - lo[axis] > 1.5) for (const f of [-.4, .4]) { const pt = [...need[1]]; pt[axis] = mid[axis] + f * (hi[axis] - lo[axis]); need.push(pt) }
      if (need.filter(solid).length < need.length) out.push(names[k][side])
    }
    return out
  }
  // How many of the four outer sides have gaps?
  function openWalls(all) {
    const bb = groupAABB(all), boxes = all.map(worldAABB).filter(b => b.min[1] < bb.min[1] + .3)
    return [[0, 'min'], [0, 'max'], [2, 'min'], [2, 'max']].filter(([k, end]) => {
      const o = 2 - k, near = boxes.filter(b => Math.abs(b[end][k] - bb[end][k]) < .3), n = 12
      let hit = 0
      for (let i = 0; i < n; i++) { const x = bb.min[o] + (i + .5) / n * (bb.max[o] - bb.min[o]); if (near.some(b => b.min[o] <= x && b.max[o] >= x)) hit++ }
      return hit < n * .9
    }).length
  }
  function openingFor(m, all) {
    const own = new Set(all.map(o => o.id))
    return ctx.openings.find(a => [...(a.deps?.required ?? []), ...(a.wallIds ?? [])].some(id => own.has(id)) || sameNoun(a.kind, m.noun) || wordsOf(a.name).some(w => sameNoun(w, m.noun)))
  }

  function arrangement(m, list, p) {
    const at = m.arrange, kind = at.kind, n = list.length
    if (n < 2) return row('placement', at, 'mismatch', `a ${kind} needs at least 2 parts, found ${n}`, p)
    const xs = list.map(o => o.pos[0]), zs = list.map(o => o.pos[2])
    if (kind === 'stack') {
      const s = [...list].sort((a, b) => a.pos[1] - b.pos[1])
      const bad = s.findIndex((o, i) => i && !evaluateRelation('on', [o], [s[i - 1]], []).ok)
      return judge('placement', at, bad < 0, `${n} levels, each on the one below`, `"${s[Math.max(0, bad)].name}" is not on top of "${s[Math.max(1, bad) - 1].name}"`, p)
    }
    if (kind === 'row') {
      const axis = Math.max(...xs) - Math.min(...xs) >= Math.max(...zs) - Math.min(...zs) ? 0 : 2
      const s = [...list].sort((a, b) => a.pos[axis] - b.pos[axis]), a = s[0].pos, b = s.at(-1).pos, len = distXZ(a, b)
      const gaps = s.slice(1).map((o, i) => distXZ(o.pos, s[i].pos)), mean = gaps.reduce((x, y) => x + y, 0) / gaps.length
      const off = at.curved ? 0 : Math.max(...s.map(o => Math.abs((o.pos[0] - a[0]) * (b[2] - a[2]) - (o.pos[2] - a[2]) * (b[0] - a[0])) / Math.max(len, .01)))
      const level = Math.max(...list.map(lowest)) - Math.min(...list.map(lowest))
      const wide = Math.max(...list.map(o => Math.max(o.size[0], o.size[2])))
      if (at.curved) row('placement', at, 'unchecked', 'Afterimage does not measure how a row curves', p)
      if (Math.max(...gaps) > mean * 1.3 || Math.min(...gaps) < mean * .7) row('placement', at, 'unchecked', `the gaps in the row differ (${m2(Math.min(...gaps))} to ${m2(Math.max(...gaps))})`, p)
      return judge('placement', at, len > .05 && off <= Math.max(.12, wide * .4) && Math.max(...gaps) <= mean * 1.6 + .02 && Math.min(...gaps) > mean * .4 && level < .1, `in a line, about ${m2(mean)} apart`, off > Math.max(.12, wide * .4) ? `not in a line: one is ${m2(off)} out` : `not evenly spaced in a line`, p)
    }
    const c = [xs.reduce((a, b) => a + b, 0) / n, 0, zs.reduce((a, b) => a + b, 0) / n], r = list.map(o => distXZ(o.pos, c))
    if (kind === 'ring') {
      const turn = list.map(o => Math.atan2(o.pos[2] - c[2], o.pos[0] - c[0]) * deg).sort((a, b) => a - b), steps = turn.map((x, i) => (turn[(i + 1) % n] - x + 360) % 360)
      return judge('placement', at, n > 2 && Math.min(...r) > .1 && Math.max(...r) <= Math.min(...r) * 1.25 && Math.max(...steps) < 360 / n * 1.6, `a ring ${m2(Math.max(...r))} from its centre`, 'not spread around a circle', p)
    }
    if (kind === 'grid') { const u = l => new Set(l.map(v => Math.round(v * 20))).size; return judge('placement', at, u(xs) > 1 && u(zs) > 1 && u(xs) * u(zs) === n, `${u(xs)} by ${u(zs)}`, 'not a full grid', p) }
    row('placement', at, 'unchecked', `Afterimage does not measure a ${kind}`, p)
  }

  function fact(m, f, list, all, p) {
    if (!all.length) return row('size', f, 'unchecked', `no solid part to measure for "${f.text}"`, p)
    const info = NOUNS.get(m.noun), whole = all.length > 1 && m.count.n === 1 && (info?.many || oneSolid(all))
    const boxes = whole ? [boxOf(list)] : all.map(worldAABB)
    if (f.kind === 'length') {
      // The height of a hoop is the height of its ring, not of the pole and board.
      const ring = f.dim === 'height' && (list.flatMap(x => x.openings).find(a => a.axis === 1) ?? (info?.open && ctx.openings.find(a => a.axis === 1 && a.kind === m.noun)))
      if (ring && info?.open) return judge('size', f, close(ring.plane, f.value, .05, .05), `opening at ${m2(ring.plane)}`, `measured height ${m2(ring.plane)}, wanted ${m2(f.value)}`, { ...p, measured: ring.plane, wanted: f.value })
      const hole = info?.open && (list.flatMap(x => x.openings)[0] ?? openingFor(m, all)), side = hole && (hole.axis === 0 ? 'z' : 'x')
      if (hole && hole.axis !== 1 && /^(?:width|height)$/.test(f.dim ?? '')) {
        const v = f.dim === 'width' ? hole[side + 'Max'] - hole[side + 'Min'] : hole.yMax - hole.yMin
        return judge('size', f, close(v, f.value, .06, .05), `opening ${m2(v)} ${f.dim === 'width' ? 'wide' : 'high'}`, `measured ${f.dim} ${m2(v)}, wanted ${m2(f.value)}`, { ...p, measured: v, wanted: f.value })
      }
      const read1 = (bb, o) => {
        const flat = [spanOf(bb, 0), spanOf(bb, 2)], own = o && !whole ? o.size : [flat[0], spanOf(bb, 1), flat[1]]
        return { height: [spanOf(bb, 1)], width: flat, length: [Math.max(...flat, ...own)], thickness: [Math.min(...own)], depth: [...flat, spanOf(bb, 1)], diameter: [Math.max(...flat)], radius: [Math.max(...flat) / 2], size: [Math.max(...own)] }[f.dim ?? 'size']
      }
      // "2 m wide" may be either way across, so both directions are fine unless a longer word is used.
      const got = boxes.map((bb, i) => read1(bb, all[i]).reduce((a, b) => Math.abs(a - f.value) <= Math.abs(b - f.value) ? a : b)), bad = got.find(v => !close(v, f.value))
      const label = f.dim ?? 'largest size'
      return judge('size', f, bad === undefined, `${label} ${m2(got[0])}`, `measured ${label} ${m2(bad ?? 0)}, wanted ${m2(f.value)}`, { ...p, measured: bad ?? got[0], wanted: f.value })
    }
    if (f.kind === 'mass') {
      const got = whole ? [all.reduce((s, o) => s + (o.mass ?? 0), 0)] : all.map(o => o.mass ?? 0), still = all.filter(o => !o.dynamic)
      if (still.length) return row('mass', f, 'unchecked', 'a fixed part, so its weight has no effect', p)
      const bad = got.find(v => !close(v, f.value, .05, .001))
      return judge('mass', f, bad === undefined, `${+got[0].toFixed(3)} kg`, `measured ${bad} kg, wanted ${f.value} kg`, { ...p, measured: bad ?? got[0], wanted: f.value })
    }
    if (f.kind === 'angle') {
      const got = f.turned ? all.map(o => Math.abs(((o.rot?.[1] ?? 0) % 180))) : all.map(slopeOf).filter(v => v != null)
      if (!got.length) return row('angle', f, 'unchecked', 'this shape has no slope Afterimage can measure', p)
      const best = got.reduce((a, b) => Math.abs(a - f.value) <= Math.abs(b - f.value) ? a : b)
      const v = whole ? best : got.find(x => Math.abs(x - f.value) > 2) ?? got[0]
      return judge('angle', f, Math.abs(v - f.value) <= 2, `${v.toFixed(1)}°`, `measured ${v.toFixed(1)}°, wanted ${f.value}°`, { ...p, measured: v, wanted: f.value })
    }
    if (f.kind === 'colour') {
      const want = f.word === 'grey' ? 'gray' : f.word, main = whole ? [all.reduce((a, b) => Math.max(...a.size) >= Math.max(...b.size) ? a : b)] : all, bad = main.find(o => !hueWord(o.color).includes(want))
      return judge('colour', f, !bad, want, `"${(bad ?? main[0]).name}" is ${hueWord((bad ?? main[0]).color)[0]}, not ${want}`, p)
    }
    if (f.kind === 'compare') {
      const v = f.what === 'height' ? all.map(o => spanOf(worldAABB(o), 1)) : f.what === 'size' ? all.map(o => Math.max(...o.size)) : f.what === 'weight' ? all.map(o => o.mass ?? 0) : null
      if (!v || all.length < 2) return row('size', f, 'unchecked', `"${f.text}" is not measured`, p)
      const spread = Math.max(...v) - Math.min(...v) > .03 * Math.max(...v)
      return judge('size', f, spread !== f.same, v.map(x => +x.toFixed(2)).join(', '), `they are ${spread ? 'different' : 'the same'} (${v.map(x => +x.toFixed(2)).join(', ')})`, p)
    }
    if (f.kind === 'motion') return motion(m, f, list, all, p)
    if (f.kind === 'quality') return quality(m, f, boxes, all, p)
    if (/^(?:wooden|metal|steel|glass|plastic|rubber|stone|concrete|brick)$/.test(f.word)) return row('word', f, 'unchecked', `materials are only a colour and a friction value, so "${f.word}" was not checked`, p)
    row('word', f, 'unchecked', `Afterimage does not measure "${f.text}"`, p)
  }

  // Everyday words get a clear yes, a clear no, and "not checked" for the values in between.
  function quality(m, f, boxes, all, p) {
    const h = Math.min(...boxes.map(b => spanOf(b, 1))), top = Math.min(...boxes.map(b => b.max[1])), big = Math.min(...boxes.map(b => Math.max(...[0, 1, 2].map(k => spanOf(b, k))))), most = Math.max(...boxes.map(b => Math.max(...[0, 1, 2].map(k => spanOf(b, k)))))
    const flat = boxes.map(b => [spanOf(b, 0), spanOf(b, 2)].sort((x, y) => x - y)), mass = Math.min(...all.map(o => o.mass ?? 1)), rough = Math.max(...all.map(o => o.friction ?? .45)), bounce = Math.min(...all.map(o => o.bounce ?? 0))
    const slope = Math.max(0, ...all.map(slopeOf).filter(v => v != null)), held = NOUNS.get(m.noun)?.flat && !NOUNS.get(m.noun)?.wall
    const table = {
      tall: [h >= 1.2, h < .6, `${m2(h)} tall`], high: held ? [top >= 1, top < .5, `top at ${m2(top)}`] : [h >= 1.2, h < .6, `${m2(h)} high`], low: [top <= .8, top > 1.5, `top at ${m2(top)}`], short: [most <= 1, most > 3, `${m2(most)}`],
      long: [flat.every(([a, b]) => b >= 4 || (b >= 1 && b >= 4 * a)), flat.some(([, b]) => b < 1), `${m2(flat[0][1])} long`], wide: [flat.every(x => x[1] >= 2), flat.some(x => x[1] < .8), `${m2(flat[0][1])} wide`], narrow: [flat.every(x => x[0] <= .8), flat.some(x => x[0] > 2), `${m2(flat[0][0])} across`],
      thin: [all.every(o => Math.min(...o.size) <= .15 * Math.max(...o.size)), all.some(o => Math.min(...o.size) > .4 * Math.max(...o.size)), `${m2(Math.min(...all[0].size))} thick`], thick: [all.every(o => Math.min(...o.size) >= .3), all.some(o => Math.min(...o.size) < .12), `${m2(Math.min(...all[0].size))} thick`],
      heavy: [mass >= 3, mass < 1.5, `${+mass.toFixed(3)} kg`], light: [Math.max(...all.map(o => o.mass ?? 1)) <= .5, Math.max(...all.map(o => o.mass ?? 1)) > 2, `${mass} kg`],
      small: [most <= .5, most > 1.2, m2(most)], tiny: [most <= .2, most > .6, m2(most)], little: [most <= .5, most > 1.2, m2(most)], large: [big >= 1, big < .6, m2(big)], big: [big >= 1, big < .6, m2(big)], huge: [big >= 2.5, big < 1.5, m2(big)], giant: [big >= 2.5, big < 1.5, m2(big)],
      icy: [rough <= .1, rough > .2, `friction ${rough}`], slippery: [rough <= .1, rough > .2, `friction ${rough}`], bouncy: [bounce >= .7, bounce < .5, `bounciness ${bounce}`], steep: [slope >= 30, slope < 20, `${slope.toFixed(0)}°`],
      fixed: [all.every(o => !o.dynamic), all.some(o => o.dynamic), all.some(o => o.dynamic) ? 'it can move' : 'fixed'], static: [all.every(o => !o.dynamic), all.some(o => o.dynamic), all.some(o => o.dynamic) ? 'it can move' : 'fixed'],
      movable: [all.every(o => o.dynamic), all.some(o => !o.dynamic), all.some(o => !o.dynamic) ? 'it is fixed' : 'movable'], dynamic: [all.every(o => o.dynamic), all.some(o => !o.dynamic), all.some(o => !o.dynamic) ? 'it is fixed' : 'movable'],
      upright: [all.every(o => upTilt(o) < 3), all.some(o => upTilt(o) > 10), 'standing'],
    }[f.word]
    if (!table) return row('quality', f, 'unchecked', `"${f.word}" is not measured`, p)
    const [yes, no, detail] = table
    row('quality', f, yes ? 'matches' : no ? 'mismatch' : 'unchecked', yes ? detail : no ? `${detail}, which is not ${f.word}` : `${detail}, so "${f.word}" is a matter of opinion`, p)
  }

  function motion(m, f, list, all, p) {
    const w = f.word, joints = jointsOf(ctx, list), free = all.filter(o => o.dynamic), launched = list.some(x => x.bodies.includes(ctx.actor))
    const height = o => gapUnder(ctx, o)
    if (w === 'tilted') { if (!m.facts.some(x => x.kind === 'angle')) judge('behaviour', f, all.some(o => (slopeOf(o) ?? 0) > 5), `${Math.max(...all.map(o => slopeOf(o) ?? 0)).toFixed(0)}°`, 'it is level', p); return }
    if (w === 'leaning') return read.relations.some(r => r.a === m && r.rel === 'against') ? null : judge('behaviour', f, all.some(o => upTilt(o) > 5), `tilted ${Math.max(...all.map(upTilt)).toFixed(0)}°`, 'it stands straight', p)
    if (w === 'standing') { // only dominoes, bottles and the like can also lie down
      if (/^(?:domino|bottle|pin|skittle|book|pillar|post|pole|cylinder|can|cup|mug|barrel)$/.test(m.noun)) judge('behaviour', f, all.every(o => o.size[1] >= .9 * Math.min(o.size[0], o.size[2]) && upTilt(o) < 10), 'upright', 'it is lying down', p)
      return
    }
    if (w === 'wrecking') { if (!joints.length) row('behaviour', f, 'unchecked', 'a wrecking ball normally hangs, and this one does not', p); return }
    if (w === 'hanging') return judge('behaviour', f, free.length > 0 && joints.some(j => { const o = all.find(q => q.id === j.a || q.id === j.b), other = ctx.items.find(q => q.id === (o.id === j.a ? j.b : j.a)); return other && worldAABB(other).max[1] > o.pos[1] + .1 }) && free.some(o => height(o) > .02), 'hangs from a joint above it', !free.length ? 'it is fixed in place, not hanging' : 'nothing above holds it with a joint', p)
    if (w === 'swinging') return judge('behaviour', f, free.length > 0 && joints.length > 0, 'turns on a joint', !free.length ? 'it is fixed and cannot swing' : 'it has no joint to swing on', p)
    if (w === 'spinning') return judge('behaviour', f, free.some(o => (o.spin ?? []).some(v => Math.abs(v) > .2)) || (joints.some(j => j.type === 'hinge') && free.length > 0), 'can spin', 'nothing makes it spin', p)
    if (w === 'falling') return judge('behaviour', f, free.length > 0 && free.some(o => height(o) > .2), 'starts in the air', free.length ? 'it is already resting' : 'it is fixed and cannot fall', p)
    if (w === 'floating') return judge('behaviour', f, all.some(o => height(o) > .1), 'off the floor', 'it rests on something', p)
    if (w === 'rolling') return launched || free.some(mover) || read.relations.some(r => r.a === m && r.rel === 'slope') ? judge('behaviour', f, free.length > 0 && free.every(o => ['Ball', 'Cylinder'].includes(o.kind)), 'free to roll', free.length ? `a ${free[0].kind.toLowerCase()} does not roll` : 'it is fixed', p) : row('behaviour', f, 'mismatch', 'nothing makes it roll', p)
    if (!free.length) return row('behaviour', f, 'mismatch', 'it is fixed and never moves', p)
    judge('behaviour', f, launched || all.some(mover) || joints.length > 0, launched ? 'it is the object you launch' : 'moves by itself', 'nothing makes it move', p)
  }

  // A part in mid-air that the sentence does not explain.
  function restingCheck(m, all, p) {
    const info = NOUNS.get(m.noun), said = [m.text, ...m.facts.map(f => f.text), ...read.relations.filter(r => r.a === m).map(r => r.rel)].join(' ')
    if (/hang|swing|fall|float|fly|above|over|air|suspend|swung|drop|across|throw/.test(said) || info?.joint || jointsOf(ctx, [{ bodies: all }]).length) return
    if (all.length > 1 && info?.many) { if (Math.min(...all.map(o => gapUnder(ctx, o))) > .06) row('placement', m, 'mismatch', `the whole ${m.noun} floats ${m2(Math.min(...all.map(o => gapUnder(ctx, o))))} above anything`, p); return }
    if (read.relations.some(r => (r.a === m || r.alt === m) && (/slope|at_top|at_air/.test(r.rel) || (r.rel === 'on' && NOUNS.get(r.b?.noun)?.slope)))) return
    if (read.distances.some(d => d.a === m && /above|below/.test(d.rel ?? ''))) return
    const wallMounted = /^(?:shelf|ledge|platform|stage|beam|girder|rail|hoop|basket|target|bridge|deck|window|slot|opening|hole)$/.test(m.noun)
    for (const o of all) {
      const gap = gapUnder(ctx, o)
      if (gap <= .06 + (o.dynamic ? .06 : 0) || !Number.isFinite(gap)) continue
      if (!o.dynamic && touchesFixed(o)) continue
      if (wallMounted && !o.dynamic) { if (!has(m, 'high')) row('placement', m, 'unchecked', `it is fixed ${m2(gap)} above what is under it`, p); return }
      return row('placement', m, 'mismatch', o.dynamic ? `"${o.name}" starts ${m2(gap)} in the air and falls` : `"${o.name}" floats ${m2(gap)} in the air`, p)
    }
  }
  function touchesFixed(o) { const bb = worldAABB(o); return ctx.items.some(q => q !== o && !q.dynamic && aabbGap(bb, worldAABB(q)) < .02) }

  for (const r of read.relations) relation(r)
  for (const d of read.distances) {
    const before = rows.length
    distance(d)
    // "drops onto a trampoline from 3 m up" is about the ball. Try the main object before calling it wrong.
    if (rows.slice(before).some(x => x.status === 'mismatch') && d.alt && things(d.alt).length) {
      const first = rows.splice(before)
      distance({ ...d, a: d.alt })
      if (rows.length === before || rows.slice(before).some(x => x.status !== 'matches')) rows.splice(before, rows.length, ...first)
    }
  }

  function relation(r) {
    const text = read.tokens.slice(Math.min(r.a?.at ?? r.from, r.from), Math.max(r.b?.to ?? 0, r.b2?.to ?? 0, r.to)).map(x => x.t).join(' ')
    const at = { ...r, text: [r.a?.noun, r.text === 'with' ? 'with' : r.text, r.b && !r.spot ? r.b.noun : null, r.b2 && `and ${r.b2.noun}`].filter(Boolean).join(' ').slice(0, 90) || text }
    const b = [...bodies(r.b)], b2 = bodies(r.b2), p = { parts: [...ids(r.a), ...ids(r.b)], relation: r.rel }
    if (!r.a || !things(r.a).length || (r.b && !things(r.b).length)) return // the missing object is already reported
    if (/^(?:approaching|toward|towards|into|facing|aimed at|pointing at|heading for)$/.test(r.rel) && b.length) {
      const inLine = m => { const x = boxOf(things(m)), y = groupAABB(b), k = Math.abs(x.center[0] - y.center[0]) >= Math.abs(x.center[2] - y.center[2]) ? 2 : 0; return bodies(m).length && x.min[k] < y.max[k] && x.max[k] > y.min[k] }
      const ok = [r.a, r.alt].some(m => m && m !== r.b && things(m).length && inLine(m))
      return row('placement', at, ok ? 'matches' : 'unchecked', ok ? 'straight ahead of it' : `it is not straight ahead, so "${r.text}" was not confirmed`, p)
    }
    if (r.unknown || r.rel === 'at_unknown') return row('placement', at, 'unchecked', `Afterimage does not measure "${r.text}"`, p)
    const test = m => place(r, m, b, b2)
    let res = test(r.a)
    if (!res) return
    if (res.ok === false && r.alt && things(r.alt).length && r.alt !== r.b) { const other = test(r.alt); if (other?.ok) res = other }
    if (r.rel === 'with') {
      if (r.soft || res.ok !== false) { if (res.ok === false) row('placement', at, 'unchecked', `it is not clear whether "${r.a.noun}" should be on "${r.b.noun}". It is not`, p); return }
      return row('placement', at, 'mismatch', res.detail, p)
    }
    if (r.soft && !res.ok) return row('placement', at, 'unchecked', `${res.detail}, but it is not clear what "${r.text}" points at`, p)
    row('placement', at, res.ok == null ? 'unchecked' : res.ok ? 'matches' : 'mismatch', res.detail, p)
    for (const o of r.others ?? []) if (o !== r.b && things(o).length) {
      const x = place(r, o, b, b2)
      if (x?.ok === false) row('placement', { ...at, text: `${o.noun} ${r.text} ${r.b?.noun ?? ''}`.trim() }, 'unchecked', `it is not clear whether this is meant too. ${x.detail}`, p)
    }
  }
  function place(r, m, b, b2) {
    const a = bodies(m), info = r.b ? NOUNS.get(r.b.noun) : null, whole = NOUNS.get(m.noun)?.many && a.length > 1
    const rel = (name, list = b, extra = {}) => evaluateRelation(name, a, list, b2, { items: ctx.items, actor: ctx.actor, openings: ctx.openings, sys: ctx.sys, mode: whole ? 'any' : 'all', openingB: (r.b && things(r.b).find(x => x.openings.length)?.openings[0]) ?? null, ...extra })
    if (!a.length) return { ok: null, detail: 'only an opening, so its place was not checked' }
    const front = (x, y) => { // which way the launch points: from the launch object to y
      const f = ctx.actor && !y.includes(ctx.actor) ? groupAABB(y).center : null
      return f ? [f[0] - ctx.actor.pos[0], f[2] - ctx.actor.pos[2]] : [1, 0]
    }
    switch (r.rel) {
      case 'with': if (has(m, 'hanging') || !info?.flat || info.wall || info.slope || info.steps || info.joint || info.springy || /^(?:crate|box|cube|block|car|truck|pillar|platform|post|bridge)$/.test(r.b.noun) || info.kinds.length === 1 && info.kinds[0] === 'Cylinder') return null
        return NOUNS.get(m.noun)?.many && a.length > 1 ? null : m.noun === 'leg' ? null : ownRest(a, b)
      case 'on':
        if (a.some(o => b.includes(o))) return { ok: null, detail: 'one is a part of the other' }
        if (info?.wall && !ownRest(a, b).ok) { const side = a.every(o => b.some(q => aabbGap(worldAABB(o), worldAABB(q)) < .05)); return { ok: side, detail: side ? 'fixed to its side' : 'it does not touch it' } }
        return info?.steps || info?.slope ? rel('on_slope') : ownRest(a, b)
      case 'slope': return info?.slope || info?.steps || b.some(o => (slopeOf(o) ?? 0) > 5) ? rel('on_slope') : { ok: null, detail: `"${r.b.noun}" has no slope to follow` }
      case 'in_front_of': case 'behind':
        if (m && things(m).some(x => x.bodies.includes(ctx.actor))) return { ok: null, detail: 'front and behind are seen from the launch object itself' }
        if (b.includes(ctx.actor)) return { ok: null, detail: 'the launch object has no front' }
        return rel(r.rel)
      case 'next_to': return rel('next_to', b, { maxGap: Math.max(.6, Math.min(1.2, .8 * Math.max(...a.concat(b).map(o => Math.max(o.size[0], o.size[2]))))) })
      case 'near': return rel('near', b, { maxGap: 2 })
      case 'touching': return rel('next_to', b, { maxGap: .03 })
      case 'between': return b.length > 1 || b2.length ? rel('between', !b2.length && b.length > 1 ? [b[0]] : b, {}) && betweenAll(a, b, b2) : { ok: null, detail: 'two ends are needed' }
      case 'inside': case 'in': case 'outside':
        if (r.rel === 'in' && info?.flat && !info.wall) { const x = ownRest(a, b); return x.ok || info.level ? x : { ok: null, detail: `Afterimage does not measure "in" for a ${r.b.noun}` } }
        if (info?.hollow || info?.open || r.b?.arrange || b.length > 1 || r.rel !== 'in') { const res = rel(r.rel === 'in' ? 'inside' : r.rel); return res }
        return { ok: null, detail: `Afterimage does not measure "in" for a ${r.b?.noun}` }
      case 'above': case 'below': return rel(r.rel)
      case 'across': return b.length < 2 ? { ok: null, detail: 'two supports are needed to check this' } : rel('across')
      case 'against': return m.facts.some(f => f.word === 'leaning') ? rel('leaning_on') : rel('next_to', b, { maxGap: .06 })
      case 'around': { const c = groupAABB(b).center, turns = a.map(o => Math.atan2(o.pos[2] - c[2], o.pos[0] - c[0]) * deg).sort((x, y) => x - y); const gap = Math.max(...turns.map((x, i) => (turns[(i + 1) % turns.length] - x + 360) % 360)); return { ok: a.length > 2 && gap < 190, detail: a.length > 2 && gap < 190 ? 'on all sides' : 'not on all sides' } }
      case 'joined': case 'attached': case 'from': {
        const mine = new Set(a.map(o => o.id)), its = new Set(b.map(o => o.id)), hop = ctx.sys.joints.some(j => (mine.has(j.a) && its.has(j.b)) || (mine.has(j.b) && its.has(j.a)))
        if (info?.open) return { ok: openingFor(r.b, b) || things(r.b).some(x => x.openings.length) ? null : false, detail: openingFor(r.b, b) ? 'the opening is there, but Afterimage does not check what it joins' : `no ${r.b.noun} was built` }
        if (hop) return { ok: true, detail: 'held by a joint' }
        if (r.rel === 'from' && !m.facts.some(f => f.word === 'hanging')) return { ok: null, detail: 'not measured' }
        return b.some(o => a.some(q => aabbGap(worldAABB(o), worldAABB(q)) < .03)) && r.rel !== 'from' ? { ok: null, detail: 'they touch, but no joint holds them' } : { ok: false, detail: `no joint connects it to the ${r.b.noun}` }
      }
      case 'left': case 'right': case 'at_left': case 'at_right': {
        const ref = b.length ? groupAABB(b).center : null, me = groupAABB(a).center
        if (!ref) return { ok: null, detail: 'left of what is not clear' }
        // Seen along the launch direction, and seen on screen (the camera looks from the front and a little to the left). Only when both agree is there one answer.
        const [fx, fz] = front(a, b), len = Math.hypot(fx, fz) || 1, dx = me[0] - ref[0], dz = me[2] - ref[2], sign = r.rel.endsWith('right') ? 1 : -1
        const launch = sign * (dx * -fz + dz * fx) / len, screen = sign * (dx + .45 * dz) / 1.1, clear = .15
        if (launch < clear && screen < clear) return { ok: false, detail: `it is not on the ${r.rel.replace('at_', '')} from any side you would look` }
        return launch > clear && screen > -clear ? { ok: true, detail: `${m2(launch)} to the ${r.rel.replace('at_', '')} along the launch direction` } : { ok: null, detail: 'left and right depend on where you stand' }
      }
      case 'at_floor': return rel('on_floor')
      case 'at_air': return { ok: a.every(o => gapUnder(ctx, o) > .1), detail: a.every(o => gapUnder(ctx, o) > .1) ? 'in the air' : 'it rests on something' }
      case 'at_top': return info?.slope && b.length === 1 ? { ok: a.some(o => { const q = groupAABB(b); return lowest(o) > q.min[1] + .7 * spanOf(q, 1) && aabbGap(worldAABB(o), q) < .15 }), detail: `lowest point at ${m2(Math.min(...a.map(lowest)))}` } : rel('at_top_of')
      case 'at_bottom': return rel('at_bottom_of')
      case 'at_corner': return rel('around_corner')
      case 'at_edge': case 'at_end': case 'at_last': case 'at_far': case 'at_middle': return spotOn(r, a, b)
    }
    return { ok: null, detail: `Afterimage does not measure "${r.text}"` }
  }
  // Standing on something with nothing else between: on the support itself, or on parts that stand on it.
  function ownRest(a, b) {
    const res = evaluateRelation('on', a, b, [], { items: ctx.items })
    if (res.ok) return res
    // On several supports at once, such as wheels or legs.
    if (b.length > 1 && a.every(o => { const x = worldAABB(o), g = groupAABB(b); return b.filter(q => { const y = worldAABB(q); return Math.abs(x.min[1] - y.max[1]) < .08 && [0, 2].every(k => x.min[k] < y.max[k] && x.max[k] > y.min[k]) }).length > 1 && [0, 2].every(k => o.pos[k] > g.min[k] && o.pos[k] < g.max[k]) })) return { ok: true, detail: 'on its supports' }
    if (a.length < 2) return res
    const base = a.filter(o => !a.some(q => q !== o && evaluateRelation('on', [o], [q], []).ok))
    return evaluateRelation('on', base.length ? base : a, b, [], { items: ctx.items })
  }
  function betweenAll(a, b, b2) {
    const ends = b2.length ? [b, b2] : [[b[0]], [b.at(-1)]]
    return evaluateRelation('between', a, ends[0], ends[1], { mode: 'all' })
  }
  function spotOn(r, a, b) {
    const info = NOUNS.get(r.b?.noun)
    if (!b.length) return { ok: null, detail: `"${r.text}" of what is not clear` }
    // Ends are judged on the largest part, such as the top of a table or the beam of a seesaw.
    const main = info?.many && b.length > 1 ? b.reduce((x, y) => x.size[0] * x.size[2] >= y.size[0] * y.size[2] ? x : y) : null, bb = main && r.rel !== 'at_last' && r.rel !== 'at_far' ? worldAABB(main) : groupAABB(b)
    const axis = spanOf(bb, 0) >= spanOf(bb, 2) ? 0 : 2, half = spanOf(bb, axis) / 2, mid = (bb.max[axis] + bb.min[axis]) / 2
    const o = a[0], along = (o.pos[axis] - mid) / Math.max(half, .01), from = ctx.actor ? Math.sign(mid - ctx.actor.pos[axis]) || 1 : 1
    if (r.rel === 'at_middle') return { ok: Math.abs(along) < .25 && Math.abs(o.pos[2 - axis] - (bb.max[2 - axis] + bb.min[2 - axis]) / 2) < Math.max(.3, spanOf(bb, 2 - axis) * .15), detail: `${m2(Math.abs(o.pos[axis] - mid))} from the middle` }
    if (r.rel === 'at_edge') {
      const near = Math.min(...[0, 2].flatMap(k => [Math.abs(o.pos[k] - bb.min[k]), Math.abs(bb.max[k] - o.pos[k])]))
      return { ok: near <= Math.max(.35, Math.max(o.size[0], o.size[2])), detail: `${m2(near)} from the edge` }
    }
    if (r.rel === 'at_end') {
      const other = read.relations.find(q => q !== r && q.rel === 'at_end' && q.b === r.b), opp = other && bodies(other.a)[0]
      if (opp && (opp.pos[axis] - mid) * (o.pos[axis] - mid) > 0) return { ok: false, detail: 'both are on the same end' }
      return { ok: Math.abs(along) >= .5 && Math.abs(along) < 1.15 && Math.abs(o.pos[2 - axis] - (bb.max[2 - axis] + bb.min[2 - axis]) / 2) <= spanOf(bb, 2 - axis) / 2 + .1, detail: Math.abs(along) >= .5 ? 'at an end' : `${m2(Math.abs(o.pos[axis] - mid))} from the middle, not at an end` }
    }
    const beyond = along * from
    if (r.rel === 'at_far' && b.length > 1) return evaluateRelation('on_far_side', a, b, [], { actor: ctx.actor })
    return { ok: beyond > .6 && Math.abs(o.pos[2 - axis] - (bb.max[2 - axis] + bb.min[2 - axis]) / 2) <= spanOf(bb, 2 - axis) / 2 && beyond < 2.2, detail: beyond > .6 ? 'at the far end' : 'not at the far end' }
  }

  function distance(d) {
    const p = {}
    if (d.pick) {
      const from = ctx.actor, v = things(d.a).filter(x => x.bodies.length && !x.bodies.includes(from)).map(x => distXZ(boxOf([x]).center, from.pos)), best = v.length ? v.reduce((x, y) => Math.abs(x - d.value) <= Math.abs(y - d.value) ? x : y) : 0
      return judge('distance', d, v.some(x => close(x, d.value, .06, .15)), `one is ${m2(best)} away`, `the closest match is ${m2(best)} away, wanted ${m2(d.value)}`, { parts: ids(d.a) })
    }
    const a = bodies(d.a), list = things(d.a)
    const point = l => { const op = l.find(x => x.openings.length)?.openings[0]; const out = []; if (l.some(x => x.bodies.length)) out.push(boxOf(l.filter(x => x.bodies.length)).center); if (op) out.push([(op.xMin + op.xMax) / 2, (op.yMin + op.yMax) / 2, (op.zMin + op.zMax) / 2]); return out }
    if (!list.length || (d.b && !things(d.b).length)) return
    p.parts = [...ids(d.a), ...ids(d.b)]
    if (d.floor || d.rel === 'above' || d.rel === 'below') {
      if (!a.length) return row('distance', d, 'unchecked', 'no solid part to measure', p)
      if (!d.floor && !things(d.b).some(x => x.bodies.length)) return row('distance', d, 'unchecked', 'it is not clear what this is measured from', p)
      const up = d.floor ? Math.min(...a.map(lowest)) : d.rel === 'above' ? boxOf(list).min[1] - boxOf(things(d.b)).max[1] : boxOf(things(d.b)).min[1] - boxOf(list).max[1]
      const centre = d.floor ? boxOf(list).center[1] : Math.abs(boxOf(list).center[1] - boxOf(things(d.b)).center[1])
      return judge('distance', d, close(up, d.value, .06, .08) || close(centre, d.value, .06, .08), `${m2(up)} ${d.rel ?? 'above the floor'}`, `measured ${m2(up)}, wanted ${m2(d.value)}`, { ...p, measured: up, wanted: d.value })
    }
    if (d.apart && d.a.clusters) return row('distance', d, 'unchecked', 'Afterimage does not measure how far apart groups are', p)
    if (d.apart && list.length > 1) {
      const c = list.map(x => boxOf([x])).sort((x, y) => x.center[0] - y.center[0] || x.center[2] - y.center[2]), axis = Math.abs(c.at(-1).center[0] - c[0].center[0]) >= Math.abs(c.at(-1).center[2] - c[0].center[2]) ? 0 : 2
      c.sort((x, y) => x.center[axis] - y.center[axis])
      const each = c.slice(1).map((x, i) => [distXZ(x.center, c[i].center), aabbGap(x, c[i])])
      const bad = each.find(e => !e.some(v => close(v, d.value, .08, .1)))
      return judge('distance', d, !bad, `${m2(each[0][0])} apart`, `measured distance ${(bad ?? each[0])[0].toFixed(2)} m, wanted ${m2(d.value)}`, p)
    }
    // "6 m away" means from the launch object, or from the object named just before.
    const before = read.mentions.findLast(m => m.index < d.a.index && things(m).length)
    const refs = d.b ? [d.b] : d.apart ? [d.a.joined ?? before] : ctx.actor && !a.includes(ctx.actor) ? ['actor', before] : [before ?? read.mentions.find(m => m !== d.a && things(m).length)]
    let best = null
    for (const ref of refs.filter(Boolean)) {
      const to = ref === 'actor' ? [{ bodies: [ctx.actor], openings: [] }] : things(ref)
      if (to.some(x => list.includes(x))) continue
      const values = point(list).flatMap(x => point(to).map(y => distXZ(x, y)))
      if (a.length && to.some(x => x.bodies.length)) values.push(aabbGap(boxOf(list.filter(x => x.bodies.length)), boxOf(to.filter(x => x.bodies.length))))
      if (d.a.arrange && list.length > 1) values.push(Math.min(...list.filter(x => x.bodies.length).flatMap(x => point(to).map(y => distXZ(boxOf([x]).center, y)))))
      const v = values.reduce((x, y) => Math.abs(x - d.value) <= Math.abs(y - d.value) ? x : y)
      if (!best || Math.abs(v - d.value) < Math.abs(best.v - d.value)) best = { v, first: values[0], name: ref === 'actor' ? ctx.actor.name : ref.noun, to }
    }
    if (!best) return row('distance', d, 'unchecked', 'there is nothing to measure from', p)
    // Openings such as a hoop are bulkier than the ring itself, so they get more room.
    const ok = close(best.v, d.value, .06, list.length && NOUNS.get(d.a.noun)?.open ? .5 : .15)
    judge('distance', d, ok, `${m2(best.v)} from ${best.name}`, `measured distance ${best.first.toFixed(2)} m from ${best.name}, wanted ${m2(d.value)}`, { ...p, measured: best.v, wanted: d.value })
    if (ok && d.rel && d.b) { const r = place({ rel: d.rel, b: d.b, text: d.rel }, d.a, bodies(d.b), []); if (r) row('placement', d, r.ok == null ? 'unchecked' : r.ok ? 'matches' : 'mismatch', r.detail, p) }
  }

  // Things that must be absent, by name, kind or id.
  for (const e of read.exclusions) {
    const hit = [...ctx.things.values()].find(x => nameWords(ctx, x).has(e.noun) || x.bodies.some(o => o.kind.toLowerCase() === e.noun)) ?? [...ctx.things.values()].find(x => fits(ctx, x, e.noun) && !read.mentions.some(m => things(m).some(y => y.id === x.id)))
    judge('exclusion', e, !hit, 'none found', `excluded "${e.noun}" is still present (${hit?.bodies[0]?.name})`)
  }

  const g = ctx.world.gravity ?? 9.81
  if (read.gravity) {
    const q = read.gravity
    if (q.value != null) judge('gravity', q, Math.abs(g - q.value) <= .06, `${g} m/s²`, `gravity is ${g} m/s², wanted ${q.value}`, { measured: g, wanted: q.value })
    else judge('gravity', q, q.below ? g < q.below : g > q.above, `${g} m/s²`, `gravity is ${g} m/s², which is not ${q.below ? 'low' : 'high'}`, { measured: g })
  } else if (Math.abs(g - 9.81) > .06) row('gravity', { text: 'gravity' }, 'mismatch', `gravity is ${g} m/s², but your sentence does not change it`)

  windRows()
  function over(c, size, bb) { return c && [0, 2].every(k => Math.abs(c[k] - (bb.min[k] + bb.max[k]) / 2) <= size[k] / 2 + spanOf(bb, k) / 2) }
  function windRows() {
    const fields = ctx.sys.fields.filter(f => f.enabled !== false && Math.hypot(...(f.acceleration ?? [0, 0, 0])) > .05)
    const named = read.mentions.filter(m => /trampoline|fan|magnet|rocket|conveyor/.test(m.noun)).flatMap(things)
    const loose = fields.filter(f => !named.some(x => x.bodies.length && over(f.center, f.size, boxOf([x]))))
    if (!read.winds.length) { if (loose.length) row('wind', { text: 'wind' }, 'mismatch', 'a force field pushes things, but your sentence does not mention one'); return }
    // Where things are and where the launch goes.
    const area = groupAABB(read.mentions.flatMap(bodies).concat(ctx.actor ? [ctx.actor] : []).filter(Boolean).length ? read.mentions.flatMap(bodies).concat(ctx.actor ?? []) : ctx.items)
    for (const w of read.winds) {
      if (w.none) { judge('wind', w, !loose.length, 'no wind', 'there is a wind field'); continue }
      const live = loose.filter(f => [0, 1, 2].every(k => Math.abs(f.center[k] - area.center[k]) <= f.size[k] / 2 + spanOf(area, k) / 2 + .2))
      if (!live.length) { row('wind', w, 'mismatch', loose.length ? 'the wind zone does not reach the scene' : 'there is no wind in the scene'); continue }
      const f = live.reduce((a, b) => Math.hypot(...a.acceleration) >= Math.hypot(...b.acceleration) ? a : b), size = Math.hypot(...f.acceleration), [x, y, z] = f.acceleration
      if (size < (w.strong ? 2 : .4) || (w.gentle && size > 6)) { row('wind', w, 'mismatch', `the wind only pushes at ${+size.toFixed(2)} m/s², which is not ${w.strong ? 'strong' : w.gentle ? 'gentle' : 'much of a wind'}`); continue }
      if (!w.way && w.word !== 'headwind' && w.word !== 'tailwind' && w.word !== 'crosswind') { row('wind', w, 'matches', `${+size.toFixed(1)} m/s²`); continue }
      if (w.way === 'up' || w.way === 'down') { judge('wind', w, (w.way === 'up' ? y : -y) > .7 * size, `blows ${w.way}`, `it does not blow ${w.way}`); continue }
      const s = w.way === 'right' ? 1 : -1, right = s * x > .5 * size, across = s * z > .5 * size, against = s * x < -.2 * size || s * z < -.2 * size
      if (!w.way) row('wind', w, 'unchecked', 'the direction of this wind was not checked')
      else row('wind', w, against || (!right && !across) ? 'mismatch' : 'matches', against || (!right && !across) ? `it blows the other way (${f.acceleration.join(', ')})` : `blows ${w.way}`)
    }
  }

  // Fixed parts that run into each other.
  const owner = new Map()
  read.mentions.forEach(m => things(m).forEach(x => x.bodies.forEach(o => owner.has(o) || owner.set(o, m))))
  const square = o => (o.rot ?? []).every(v => Math.abs(v % 90) < .01) && o.kind !== 'Ramp', fixed = ctx.items.filter(o => !o.dynamic && square(o)).map(o => ({ o, bb: worldAABB(o) }))
  let clashes = 0
  for (let i = 0; i < fixed.length && clashes < 3; i++) for (let j = i + 1; j < fixed.length && clashes < 3; j++) {
    const { o: a, bb: x } = fixed[i], { o: b, bb: y } = fixed[j], ma = owner.get(a), mb = owner.get(b)
    if (!ma || !mb || (ma === mb && NOUNS.get(ma.noun)?.many) || read.relations.some(r => (r.a === ma && r.b === mb) || (r.a === mb && r.b === ma)) && /inside|in|joined|attached/.test([...relWords].join())) continue
    const deep = Math.min(...[0, 1, 2].map(k => Math.min(x.max[k], y.max[k]) - Math.max(x.min[k], y.min[k])))
    if (deep > .05 && deep > .2 * Math.min(...a.size, ...b.size)) { clashes++; row('overlap', { text: `${a.name} and ${b.name}` }, 'mismatch', `they run ${m2(deep)} into each other`, { parts: [a.id, b.id] }) }
  }

  // Parts the sentence never asked for.
  const goalWords = new Set([...wordsOf(goalText), ...wordsOf([].concat(assumptions).slice(0, 40).join(' '))])
  const spare = [...ctx.things.values()].filter(x => !x.bodies.some(o => owner.has(o)) && !x.bodies.includes(ctx.actor))
  const me = ctx.actor
  if (me && !owner.has(me) && gapUnder(ctx, me) > .15 && !ctx.sys.joints.some(j => j.a === me.id || j.b === me.id)) row('placement', { text: me.name }, 'unchecked', `the launch object starts ${m2(gapUnder(ctx, me))} in the air`)
  const aloft = ctx.items.filter(o => !o.dynamic && !owner.has(o) && !standing().has(o))
  if (aloft.length && ctx.world.floor !== false) row('placement', { text: aloft[0].name }, 'unchecked', `a fixed part that hangs in the air, ${m2(gapUnder(ctx, aloft[0]))} above what is under it`)
  const extras = [...new Set(spare.map(x => x.bodies[0].name.replace(/ \d+$/, '')))]
  for (const u of read.unread) row('word', u, 'unchecked', `Afterimage does not measure "${u.text}"`)
  return { rows, bound, extras, spare, goalWords }
}
