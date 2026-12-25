// Measures in the built world what the user's sentence asks for. Each result is
// 'matches' (measured and right), 'mismatch' (measured and wrong) or 'unchecked' (not measurable here).
import { worldAABB } from './preflight.js'
import { distXZ, aabbGap, groupAABB, evaluateRelation } from './placements.js'
import { NOUNS, DEVICES, DEVICE_FAMILY, sameNoun, singularize, wordsOf, tokenize } from './claims-read.js'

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
  const sys = { joints: [], fields: [], agents: [], links: [], water: [], surfaces: [], magnets: [], triggers: [], ...(world.systems ?? {}) }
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
const PIECE = /^(?:support|leg|side|base|frame|edge|rail|rim|link|mount|stand|holder|axle|foot|cap|arm|hook|brace|bracket|post|wall|corner|hinge|tip|lid)$/
const headNoun = x => { const w = wordsOf(x.bodies[0]?.name).filter(v => v.length > 2), last = w.at(-1); if (w.length > 1 && PIECE.test(last)) return last; return w.findLast(v => NOUNS.has(v)) ?? w.findLast(v => v.length > 2) }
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
const waterThing = w => ({ id: w.id, openings: [], water: w, bodies: [{ id: w.id, kind: 'Box', name: w.name ?? 'Water', pos: w.center, size: w.size, rot: [0, 0, 0], dynamic: false, water: true, color: '#4168e0' }] })
export function bindMentions(ctx, read, claims) {
  const notes = [], bound = read.mentions.map(() => null)
  // Ropes and springs are not parts, and a pool is its water, not its walls.
  for (const m of read.mentions) {
    m.family = DEVICE_FAMILY.get(m.noun) ?? null
    if (m.family === 'water' && ctx.sys.water.length) bound[m.index] = ctx.sys.water.map(waterThing)
  }
  const handled = m => /^(?:rope|spring|water)$/.test(m.family ?? '') || /^(?:tank|bath|tub)$/.test(m.noun) && bound[m.index]
  const sorted = claims.map(c => ({ c, spans: findPhrase(read.tokens, c.phrase), parts: resolveParts(ctx, c.parts), of: resolveParts(ctx, c.of) }))
    .filter(x => x.spans.length).sort((a, b) => (a.spans[0][1] - a.spans[0][0]) - (b.spans[0][1] - b.spans[0][0]))
  for (const m of read.mentions) if (m.tail) {
    const named = [...ctx.things.values()].some(x => nameWords(ctx, x).has(m.tail.word))
    if (named) m.noun = m.tail.word
    else read.unread.push(m.tail)
  }
  for (const m of read.mentions) {
    if (handled(m)) { m.claimed = sorted.some(({ spans }) => spans.some(([a, b]) => m.at >= a && m.at < b)); continue }
    for (const { c, spans, parts, of } of sorted) {
      const span = spans.find(([a, b]) => m.at >= a && m.at < b)
      if (!span) continue
      m.claimed = true
      const inside = read.mentions.filter(q => q.at >= span[0] && q.at < span[1])
      const pool = inside.length > 1 ? [...parts.things, ...of.things] : parts.things
      let pick = pool.filter(x => fits(ctx, x, m.noun))
      // A phrase about one object: every listed part counts, so an unrelated one shows up as wrong.
      // "hung from a beam" may list the lamp as its part and the beam as what it is measured from.
      if (inside.length === 1) {
        if (!pick.length) pick = of.things.filter(x => fits(ctx, x, m.noun))
        else pick = pool
        if (!pick.length && pool.length && c.of !== undefined) pick = [...ctx.things.values()].filter(x => fits(ctx, x, m.noun))
        if (!pick.length) pick = pool
      }
      else if (!pick.length && inside[0] === m) pick = parts.things.filter(x => !inside.some(q => q !== m && fits(ctx, x, q.noun)))
      if (c.opening !== undefined && !pick.length && NOUNS.get(m.noun)?.open) pick = ctx.openings.filter(a => a.kind === m.noun || wordsOf(a.name).includes(m.noun)).map(a => ({ id: a.id, bodies: [], openings: [a] }))
      if (inside.length > 1 && pick.length > 1 && m.count.n === 1) { const own = pick.filter(x => headNoun(x) === m.noun); if (own.length) pick = own } // "Button post" is a post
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
  for (const m of read.mentions) if (!bound[m.index] && !handled(m)) {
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
export function hueWord(hex) {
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
// Ropes and springs hold things too.
const linksOf = (ctx, things) => { const ids = new Set(things.flatMap(x => x.bodies.map(o => o.id))); return ctx.sys.links.filter(j => ids.has(j.a) || ids.has(j.b)) }
const jointsOf = (ctx, things) => { const ids = new Set(things.flatMap(x => x.bodies.map(o => o.id))); return ctx.sys.joints.filter(j => ids.has(j.a) || ids.has(j.b)) }

// ---- the full list of results ----
// The sizes in a list such as "40cm, 30cm and 20cm", smallest first, when there is one for each of n parts.
function sizeList(text, n) {
  const one = '\\d+(?:\\.\\d+)?\\s*(?:cm|mm|m)\\b', found = new RegExp(`${one}(?:\\s*(?:,|and|,\\s*and)\\s*${one})+`, 'i').exec(text ?? '')
  const list = found?.[0].match(new RegExp(one, 'gi')).map(x => parseFloat(x) * (/cm$/i.test(x) ? .01 : /mm$/i.test(x) ? .001 : 1))
  return list?.length === n ? list.sort((a, b) => a - b) : null
}
// A toy or a model is smaller than the real thing. A place that the scene is set in is not one of its parts.
const PRETEND = /\b(?:toy|model|miniature|mini|tiny|little|scale)\b/i
const PLACE = /^(?:the|my|our|his|her|a|an)?\s*(?:bedroom|living room|classroom|kitchen|bathroom|office|garage|garden|yard|playground|gym|warehouse|street|driveway|room)$/i
const nounWords = m => String(m.text ?? '').toLowerCase().split(/[^a-z]+/).filter(w => w.length > 2 && w !== m.noun && !/^(?:the|one|another|other|small|big|heavy|light|launch|second|first)$/.test(w))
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
    if (m.family === 'rope' || m.family === 'spring' || (m.family === 'water' && ctx.sys.water.length)) { m.ok = true; deviceRows(m, list); continue }
    if (info?.gap) { m.ok = true; gapRows(m, list); continue }
    if (!list.length) {
      if (DEVICES.has(m.noun) && DEVICES.get(m.noun).test(devices)) row('object', m, 'matches', `the scene has a working ${m.noun}`)
      else if ((!info && !DEVICES.has(m.noun)) || /^(?:hole|gap|crack|notch)$/.test(m.noun)) row('object', m, 'unchecked', `Afterimage does not know what "${m.noun}" should be, and no part has that name`)
      else if (/^(?:floor|ground)$/.test(m.noun) && ctx.world?.floor !== false) row('object', m, 'matches', 'the floor that every scene has')
      else row('object', m, [...ctx.things.values()].some(x => fits(ctx, x, m.noun)) || read.mentions.some(q => q.madeOf === m) || m.words.some(w => NOUNS.has(w) && !sameNoun(w, m.noun)) ? 'unchecked' : 'mismatch', `nothing in the scene is a ${m.noun}`)
      continue
    }
    m.ok = true
    // How many. Each part counts once, and a copy in the same place does not count.
    const many = info?.many || (list.length === 1 && all.length > 1) || m.madeOf || (!info && !DEVICES.has(m.noun) && m.claimed && m.count.n === 1 && bodies(m).length > 1) || (info && (info.wall || /platform|stage/.test(m.noun)) && m.count.n === 1 && list.length > 1 && oneSolid(bodies(m))), solid = list.filter(x => x.bodies.length)
    const distinct = solid.filter((x, i) => !solid.slice(0, i).some(y => { const a = boxOf([x]), b = boxOf([y]); return Math.hypot(...a.center.map((v, k) => v - b.center[k])) < .25 * Math.min(...[0, 1, 2].map(k => Math.min(spanOf(a, k), spanOf(b, k)))) + .005 }))
    const right = distinct.filter(x => fits(ctx, x, m.noun) || drawnAs(x, m.noun) || !NOUNS.has([...nameWords(ctx, x)].find(w => NOUNS.has(w) && !GENERIC.has(w)) ?? ''))
    const same = [...ctx.things.values()].filter(x => !list.some(y => y.id === x.id || y.bodies.some(o => x.bodies.includes(o))) && (headNoun(x) === m.noun || (m.noun === 'ball' && x.bodies[0]?.kind === 'Ball' && x.bodies.length === 1))
      && !read.mentions.some(q => q !== m && things(q).some(y => y.id === x.id || y.bodies.some(o => x.bodies.includes(o)))))
    // "The cue ball" is one ball among others when its part has that name and they do not.
    const special = m.count.n === 1 && list.length === 1 ? nounWords(m).filter(w => nameWords(ctx, list[0]).has(w)) : []
    const extra = many ? [] : same.filter(x => special.every(w => nameWords(ctx, x).has(w)) && x.bodies[0] !== ctx.actor && !(m.count.n === 1 && read.mentions.some(q => q !== m && !sameNoun(q.noun, m.noun) && nameWords(ctx, x).has(q.noun))))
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
    if (m.madeOf && info?.steps && all.length > 2) wholeShape(m, info, [{ id: m.noun, bodies: all, openings: [] }], all, p)
    else if (m.madeOf) row('shape', m, 'unchecked', `Afterimage does not check what the pieces look like together`, p)
    else if (info && all.length) {
      const single = !many || all.length === 1 || (m.count.n !== 1 && list.every(x => x.bodies.length < 2))
      const badKind = single ? all.filter(o => !info.kinds.includes(o.kind)) : []
      const bigs = single ? all.map(o => Math.max(...o.size)) : [Math.max(...[0, 1, 2].map(k => spanOf(boxOf(list), k)))]
      if (badKind.length) row('shape', m, 'mismatch', `"${badKind[0].name}" is drawn as a ${badKind[0].kind.toLowerCase()}, not as a ${m.noun}`, p)
      else if (bigs.some(v => v < info.min - .001 || v > info.max)) row('shape', m, m.facts.some(f => f.kind === 'length' || f.word === 'toy') || PRETEND.test(m.text) || PLACE.test(m.text) || read.distances.some(d => d.a === m) && bigs.every(v => v > info.min / 3 && v < info.max * 2) ? 'unchecked' : 'mismatch', `${m2(bigs.find(v => v < info.min - .001 || v > info.max))} across is not a believable size for a ${m.noun}`, p)
      else if (info.wall && single && all.some(o => spanOf(worldAABB(o), 1) < .3)) row('shape', m, 'mismatch', `only ${m2(Math.min(...all.map(o => spanOf(worldAABB(o), 1))))} high, too low for a ${m.noun}`, p)
      else if (info.upright && single && all.some(o => o.size[1] < 1.15 * Math.min(o.size[0], o.size[2]))) row('shape', m, 'mismatch', `not taller than it is wide, so not a standing ${m.noun}`, p)
      else if (info.long && all.length === 1 && Math.max(...all[0].size) < 2.2 * [...all[0].size].sort((a, b) => a - b)[1] && !/ledge|shelf/.test(m.noun) && !m.words.some(w => /^(?:target|sign|score|notice|black|white|back|card)$/.test(w))) row('shape', m, 'unchecked', `not much longer than it is wide`, p)
      else if (info.level && all.length === 1 && (upTilt(all[0]) > 3 || Math.max(all[0].size[0], all[0].size[2]) < 4 * all[0].size[1])) row('shape', m, 'mismatch', `not flat and level, so not a ${m.noun}`, p)
      else if (info.stand && single) row('shape', m, 'matches', `a plain ${all[0].kind.toLowerCase()} stands in for it`, p)
      else if (m.family === 'belt') row('shape', m, 'matches', 'a flat, level surface', p)
      else wholeShape(m, info, list, all, p)
      if (!many && all.length > 1 && !m.facts.some(f => f.kind === 'compare' || f.word === 'different') && Math.max(...bigs) > 1.8 * Math.min(...bigs)) row('shape', m, 'unchecked', `their sizes differ a lot (${m2(Math.min(...bigs))} to ${m2(Math.max(...bigs))})`, p)
    } else if (all.length && !DEVICES.has(m.noun)) row('shape', m, 'unchecked', `Afterimage cannot tell whether a ${[...new Set(all.map(o => o.kind.toLowerCase()))].join(' and ')} looks like a ${m.noun}`, p)
    if (info?.joint && !jointsOf(ctx, list).length) row('behaviour', m, 'mismatch', `nothing in this ${m.noun} can turn: it has no joint`, p)
    if (info?.springy && all.length < 2 && !all.some(o => o.bounce >= .6 || surfacesOf([o], 'bouncy').length)) row('behaviour', m, 'unchecked', 'something throws things up here, but there is no pad', p)
    else if (info?.springy && !surfacesOf(all, 'bouncy').length) judge('behaviour', m, all.some(o => Math.min(o.size[0], o.size[2]) >= .7 && o.size[1] < .5 * o.size[0]) && (all.some(o => o.bounce >= .6) || ctx.sys.fields.some(f => f.enabled !== false && f.acceleration?.[1] > 9.81 && over(f.center, f.size, boxOf(list)))), 'bounces', `it does not bounce (bounciness ${Math.max(0, ...all.map(o => o.bounce ?? 0))})`, p)
    if (m.family === 'belt' || m.family === 'magnet') { partDevice(m, all, p) } else if (DEVICES.has(m.noun) && all.length) {
      if (DEVICES.get(m.noun).test(devices)) row('behaviour', m, 'matches', `the scene has a working ${m.noun}`, p)
      else row('behaviour', m, jointsOf(ctx, list).length ? 'unchecked' : 'mismatch', jointsOf(ctx, list).length ? `held by a joint, but Afterimage cannot check that it works like a ${m.noun}` : `only a plain ${all[0].kind.toLowerCase()} with this name: nothing works like a ${m.noun}`, p)
    }
    if (m.rows) gridRows(m, distinct.map(x => x.bodies[0]), p)
    else if (m.arrange) arrangement(m, distinct.map(x => x.bodies[0]), p)
    if (/^(?:goalkeeper|goalie|keeper)$/.test(m.noun) && all.length && ctx.actor && !read.relations.some(r => r.a === m)) {
      const goal = read.mentions.find(q => /^(?:goal|net)$/.test(q.noun) && things(q).length)
      const mouth = goal && (things(goal).flatMap(x => x.openings)[0] ?? ctx.openings.find(q => q.kind === 'goal')), k = mouth?.axis ?? 0, way = mouth && k !== 1 ? Math.sign(mouth.plane - ctx.actor.pos[k]) : 0
      if (goal && (!evaluateRelation('in_front_of', all, bodies(goal), [], { actor: ctx.actor, items: ctx.items }).ok || (way && all.some(o => way * (o.pos[k] - mouth.plane) > 0)))) row('placement', m, 'unchecked', `it does not stand in front of the ${goal.noun}`, p)
    }
    for (const f of m.facts) fact(m, f, list, all, p)
    if (all.length && (m.noun === 'ice' || m.words.some(w => /^(?:ice|icy)$/.test(w))) && /^(?:ice|rink|floor|patch|sheet|surface|lane|track|road|field)$/.test(m.noun)) quality(m, { ...m, word: 'icy' }, all.map(worldAABB), [all.reduce((a, b) => a.size[0] * a.size[2] >= b.size[0] * b.size[2] ? a : b)], p)
    { // A ball with a size everyone knows, when it is far off.
      const known = { tennis: .067, golf: .043, pool: .057, snooker: .052, basketball: .24, beachball: .4 }[m.words.at(-1)] ?? { basketball: .24, marble: .02 }[m.noun]
      if (known && all.length && all.every(o => o.kind === 'Ball')) { const v = Math.max(...all.map(o => o.size[0])); if (v > 5 * known && !m.facts.some(f => f.kind === 'length')) row('shape', m, m.noun === 'marble' ? 'unchecked' : 'mismatch', `${m2(v)} across, a real one is about ${m2(known)}`, p) }
    }
    restingCheck(m, all, p)
  }

  function surfacesOf(all, type) { const own = new Set(all.map(o => o.id)); return ctx.sys.surfaces.filter(f => own.has(f.part) && (!type || f.type === type)) }
  // Values the sentence gives in words around a device: "snaps at 120 N".
  function said(type, m) { return read.phrases.filter(p => p.type === type && !p.done && (p.of === m || p.next === m || (type !== 'magnet' && p.after[0] === m))) }
  function values(type, m, got, unit, label, tol = .08) {
    for (const f of m.facts.filter(f => f.kind === type).concat(said(type, m))) {
      f.done = true
      const list = [].concat(got).filter(v => v != null)
      if (f.value == null) row('behaviour', f, list.length ? 'matches' : 'mismatch', list.length ? `${label} ${+list[0].toFixed(3)} ${unit}` : `no ${label} is set`)
      else if (!list.length) row('behaviour', f, 'mismatch', `no ${label} is set, wanted ${+f.value.toFixed(3)} ${unit}`)
      else if (new Set(list.map(v => v.toFixed(3))).size > 1) row('behaviour', f, 'unchecked', `there are several, with ${list.map(v => +v.toFixed(2)).join(' and ')} ${unit}`)
      else {
        const v = list[0], off = Math.abs(v - f.value) / Math.max(Math.abs(f.value), 1e-9)
        row('behaviour', f, off <= tol ? 'matches' : off <= .2 ? 'unchecked' : 'mismatch', off <= tol ? `${label} ${+v.toFixed(3)} ${unit}` : `${label} is ${+v.toFixed(3)} ${unit}, wanted ${+f.value.toFixed(3)}`, { measured: v, wanted: f.value })
      }
    }
  }
  function deviceRows(m, list) {
    const facts = kind => m.facts.filter(f => f.kind === kind), n = m.count.n
    if (m.family === 'water') {
      row('object', m, 'matches', 'water that lifts and slows things', { parts: ctx.items.filter(o => list.some(x => o.id.startsWith(x.id + '_wall'))).map(o => o.id) })
      if (n > 1 || m.count.min > 1) judge('count', m, n ? list.length === n : list.length >= m.count.min, `${list.length} found`, `expected ${n ?? `at least ${m.count.min}`}, found ${list.length}`)
      const first = list.length === 1 ? list[0].water : null
      for (const f of m.facts) {
        if (f.kind !== 'length' || !first) { if (f.kind === 'colour') continue; row('word', f, 'unchecked', `Afterimage does not measure "${f.text}" for water`); continue }
        const [x, y, z] = first.size, dim = f.dim ?? 'size', got = /^(?:depth|height)$/.test(dim) ? [y] : dim === 'length' ? [Math.max(x, z)] : [x, z]
        const v = got.reduce((a, b) => Math.abs(a - f.value) <= Math.abs(b - f.value) ? a : b)
        row('size', f, close(v, f.value, .06, .03) ? 'matches' : close(v, f.value, .12, .05) || dim === 'size' ? 'unchecked' : 'mismatch', `the water is ${m2(v)} ${dim === 'depth' || dim === 'height' ? 'deep' : dim === 'length' ? 'long' : 'across'}, wanted ${m2(f.value)}`, { measured: v, wanted: f.value })
      }
      const flow = Math.max(0, ...list.map(x => Math.hypot(...(x.water.current ?? [0, 0, 0]))))
      for (const s of said('still', m)) { s.done = true; judge('behaviour', s, flow < .02, 'the water does not flow', `the water flows at ${+flow.toFixed(2)} m/s`) }
      if (/^(?:river|stream)$/.test(m.noun) && flow < .02) row('behaviour', m, 'unchecked', 'this water does not flow')
      values('current', m, flow > .02 ? flow : null, 'm/s', 'current')
      return
    }
    // A chain can also be a row of solid pinned links.
    const links = ctx.sys.links.filter(l => l.type === m.family), other = ctx.sys.links.filter(l => l.type !== m.family)
    const solid = m.family === 'rope' && ctx.items.some(o => /\b(?:chain|rope|link|cord)\b/i.test(o.name) && ctx.sys.joints.some(j => j.a === o.id || j.b === o.id))
    m.links = links
    if (!links.length && solid) bound[m.index] = ctx.items.filter(o => /\b(?:chain|rope|link|cord)\b/i.test(o.name)).map(o => ({ id: o.id, bodies: [o], openings: [] }))
    if (!links.length) return solid ? row('object', m, 'matches', 'made of pinned links') : row('object', m, 'mismatch', other.length ? `the scene has a ${other[0].type}, not a ${m.noun}` : `nothing in the scene works like a ${m.noun}`)
    row('object', m, 'matches', `a working ${m.family}`)
    if (n > 1 || m.count.min > 1) judge('count', m, n ? links.length === n : links.length >= m.count.min, `${links.length} found`, `expected ${n ?? `at least ${m.count.min}`}, found ${links.length}`)
    for (const f of facts('length')) {
      const got = links.map(l => l.length ?? l.restLength).filter(v => v != null), bad = got.find(v => !close(v, f.value, .06, .03))
      if (/^(?:thickness|width|diameter|radius)$/.test(f.dim ?? '') || !got.length) row('size', f, 'unchecked', `a ${m.noun} has no thickness here`)
      else if (links.length > 1 && bad !== undefined && got.some(v => close(v, f.value, .06, .03))) row('size', f, 'unchecked', `there are several, ${got.map(m2).join(' and ')} long`)
      else row('size', f, bad === undefined ? 'matches' : close(bad, f.value, .15, .1) ? 'unchecked' : 'mismatch', `${m2(bad ?? got[0])} long, wanted ${m2(f.value)}`, { measured: bad ?? got[0], wanted: f.value })
    }
    values('stiffness', m, links.map(l => l.stiffness), 'N/m', 'stiffness')
    values('force', m, links.map(l => l.breakForce), 'N', 'breaking load')
    values('break', m, links.map(l => l.breakForce), 'N', 'breaking load')
    for (const f of m.facts) if (!/^(?:length|stiffness|force|break|colour)$/.test(f.kind) && !/^(?:hanging|swinging)$/.test(f.word) && !(f.kind === 'word' && /^(?:same|different|other|first|second|last)$/.test(f.word))) row('word', f, 'unchecked', `Afterimage does not measure "${f.text}" for a ${m.noun}`)
  }
  // Belts and magnets are parts with something added in the world's systems.
  function partDevice(m, all, p) {
    const own = new Set(all.map(o => o.id))
    if (m.family === 'belt') {
      const run = ctx.sys.surfaces.filter(f => f.type === 'conveyor' && own.has(f.part)), f = run[0]
      if (!f) return row('behaviour', m, 'mismatch', 'only a plain part with this name: it carries nothing', p)
      row('behaviour', m, 'matches', `carries things at ${+Math.abs(f.speed).toFixed(2)} m/s`, p)
      values('speed', m, Math.abs(f.speed), 'm/s', 'belt speed')
      const host = all.find(o => o.id === f.part), yaw = (host.rot?.[1] ?? 0) * RAD, [x, , z] = f.direction, s = Math.sign(f.speed) || 1, way = [s * (x * Math.cos(yaw) + z * Math.sin(yaw)), s * (z * Math.cos(yaw) - x * Math.sin(yaw))]
      for (const q of read.phrases.filter(q => !q.done && ((q.type === 'belt' && (q.of === m || q.next === m)) || (q.type === 'speed' && read.phrases.some(b => b.type === 'belt' && b.of === m))))) {
        q.done = true
        const at = q
        if (q.value != null) { const off = Math.abs(Math.abs(f.speed) - q.value) / Math.max(q.value, .01); row('behaviour', at, off <= .08 ? 'matches' : off <= .2 ? 'unchecked' : 'mismatch', `the belt runs at ${+Math.abs(f.speed).toFixed(2)} m/s, wanted ${+q.value.toFixed(2)}`, p) }
        if (/^(?:toward|away)/.test(q.word ?? '')) {
          const to = q.next && things(q.next).length ? boxOf(things(q.next)).center : null
          if (!to) { row('behaviour', at, 'unchecked', 'it is not clear what the belt runs towards', p); continue }
          const d = [to[0] - host.pos[0], to[2] - host.pos[2]], c = (way[0] * d[0] + way[1] * d[1]) / (Math.hypot(...d) || 1) * (/^away/.test(q.word) ? -1 : 1)
          row('behaviour', at, c > .7 ? 'matches' : c < -.2 ? 'mismatch' : 'unchecked', c > .7 ? `runs ${q.word} the ${q.next.noun}` : c < -.2 ? 'it runs the other way' : 'it runs across, so the direction is not clear', p)
        } else if (q.word) row('behaviour', at, 'unchecked', `"${q.text}" depends on where you stand`, p)
        else if (q.value == null) row('behaviour', at, 'matches', 'the belt runs', p)
      }
      return
    }
    const pull = ctx.sys.magnets.filter(g => own.has(g.part) || (g.center && all.some(o => distXZ(o.pos, g.center) < .6 * Math.max(...o.size)))), g = pull[0]
    if (!g) return row('behaviour', m, 'mismatch', 'only a plain part with this name: it neither pulls nor pushes', p)
    row('behaviour', m, 'matches', g.strength > 0 ? 'it pulls' : 'it pushes', p)
    for (const q of read.phrases) {
      if (q.done || !/^(?:magnet|reach)$/.test(q.type)) continue
      q.done = true
      if (q.type === 'reach') { row('behaviour', q, close(g.range, q.value, .08, .05) ? 'matches' : close(g.range, q.value, .2, .1) ? 'unchecked' : 'mismatch', `it reaches ${m2(g.range)}, wanted ${m2(q.value)}`, p); continue }
      if (q.value != null) { const v = Math.abs(g.strength); row('behaviour', q, close(v, q.value, .08, .1) ? 'matches' : close(v, q.value, .2, .1) ? 'unchecked' : 'mismatch', `strength ${v} N, wanted ${+q.value.toFixed(2)} N`, p); continue }
      const push = /^(?:rep|push)/.test(q.word ?? '')
      judge('behaviour', q, push === g.strength < 0, push ? 'pushes away' : 'pulls in', push ? 'it pulls instead of pushing' : 'it pushes instead of pulling', p)
      if (q.next && things(q.next).length && g.only && !bodies(q.next).some(o => g.only.includes(o.id))) row('behaviour', q, 'mismatch', `it does not act on the ${q.next.noun}`, p)
    }
  }
  // The free width between two parts, or the narrow side of an opening.
  function gapRows(m, list) {
    const hole = list.find(x => x.openings.length)?.openings[0] ?? (ctx.openings.length === 1 ? ctx.openings[0] : null)
    const rel = read.relations.find(r => r.a === m && r.rel === 'between'), ends = rel ? [...bodies(rel.b), ...bodies(rel.b2)] : bodies(m)
    let wide = null
    if (ends.length === 2) { const [x, y] = ends.map(worldAABB), k = [0, 2].map(k => Math.max(x.min[k], y.min[k]) - Math.min(x.max[k], y.max[k])); wide = Math.max(...k) }
    else if (hole) wide = hole.axis === 0 ? hole.zMax - hole.zMin : hole.axis === 2 ? hole.xMax - hole.xMin : Math.min(hole.xMax - hole.xMin, hole.zMax - hole.zMin)
    if (wide == null) return row('object', m, 'unchecked', 'Afterimage cannot tell which gap this is')
    judge('object', m, wide > .01, `a gap of ${m2(wide)}`, 'there is no gap here')
    for (const f of m.facts) {
      if (f.kind !== 'length' || !/^(?:width|length|size|diameter)$/.test(f.dim ?? 'size')) { row('word', f, 'unchecked', `Afterimage does not measure "${f.text}" for a gap`); continue }
      row('size', f, close(wide, f.value, .07, .03) ? 'matches' : close(wide, f.value, .2, .08) ? 'unchecked' : 'mismatch', `the gap is ${m2(wide)}, wanted ${m2(f.value)}`, { measured: wide, wanted: f.value })
    }
  }
  // "Two rows of three": some direction must split the parts that way.
  function gridRows(m, list, p) {
    const { n, each } = m.rows, split = k => { const s = list.map(o => o.pos[k]).sort((a, b) => a - b), size = Math.min(...list.map(o => o.size[k])), out = [1]; s.slice(1).forEach((v, i) => { if (v - s[i] > .5 * size) out.push(1); else out[out.length - 1]++ }); return out }
    const good = [0, 2].some(k => { const g = split(k); return g.length === n && g.every(v => v === (each ?? g[0])) })
    judge('placement', m.rows, good, `${n} rows${each ? ` of ${each}` : ''}`, `the parts stand in ${split(0).length} by ${split(2).length} lines, not in ${n} rows${each ? ` of ${each}` : ''}`, p)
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
    if (!info.steps && m.count.n !== 1 && list.every(x => x.bodies.length < 2)) return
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
      return judge('shape', m, rest.some(o => evaluateRelation('on', [pad], [o], []).ok) && Math.min(pad.size[0], pad.size[2]) >= .7, 'a pad on a frame', 'the pad is not on its frame', p)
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
    if (n < 2) return row('placement', at, m.count.n > 1 ? 'mismatch' : 'unchecked', `a ${kind} needs at least 2 parts, found ${n}`, p)
    const xs = list.map(o => o.pos[0]), zs = list.map(o => o.pos[2])
    if (kind === 'stack') {
      const s = [...list].sort((a, b) => a.pos[1] - b.pos[1])
      const bad = s.findIndex((o, i) => i && !evaluateRelation('on', [o], [s[i - 1]], []).ok)
      return judge('placement', at, bad < 0, `${n} levels, each on the one below`, `"${s[Math.max(0, bad)].name}" is not on top of "${s[Math.max(1, bad) - 1].name}"`, p)
    }
    if (kind === 'pile' || kind === 'pyramid') {
      const low = Math.min(...list.map(lowest)), size = Math.min(...list.map(o => o.size[1])), level = o => Math.round((lowest(o) - low) / size), rows = []
      for (const o of list) rows[level(o)] = (rows[level(o)] ?? 0) + 1
      const loose = list.find(o => level(o) > 0 && !list.some(q => q !== o && lowest(q) < lowest(o) - .3 * size && aabbGap(worldAABB(o), worldAABB(q)) < .05)), tall = rows.length > 1
      const even = kind === 'pile' || rows.every((v, i) => v && (!i || v < rows[i - 1]))
      return judge('placement', at, tall && even && !loose, `levels of ${rows.join(', ')}`, loose ? `"${loose.name}" rests on none of the others` : tall ? `levels of ${[...rows].map(v => v ?? 0).join(', ')} do not make a ${kind}` : 'they all stand on one level', p)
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
    if (kind === 'triangle' && n === 3) {
      const [a, b, c] = list.map(o => o.pos), area = Math.abs((b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0])), long = Math.max(distXZ(a, b), distXZ(b, c), distXZ(a, c))
      return judge('placement', at, area > .15 * long * long, 'three corners', 'they stand in one line', p)
    }
    if (kind === 'triangle') { // bowling pins: 1, 2, 3 and so on along some direction
      const good = [0, 2].some(k => { const lines = Object.values(list.reduce((g, o) => { const key = Math.round(o.pos[k] * 20); (g[key] ??= []).push(o); return g }, {})).map(x => x.length).sort((a, b) => a - b); return lines.length > 1 && lines.every((v, i) => v === i + 1) })
      return row('placement', at, good ? 'matches' : 'unchecked', good ? 'rows of 1, 2, 3 and so on' : 'Afterimage could not tell whether this is a triangle', p)
    }
    row('placement', at, 'unchecked', `Afterimage does not measure a ${kind}`, p)
  }

  function fact(m, f, list, all, p) {
    if (!all.length) return row('size', f, 'unchecked', `no solid part to measure for "${f.text}"`, p)
    const info = NOUNS.get(m.noun), whole = all.length > 1 && m.count.n === 1 && (info?.many || oneSolid(all))
    const boxes = whole ? [boxOf(list)] : all.map(worldAABB)
    if (f.kind === 'length') {
      if (f.each && (info?.steps || (m.noun === 'step' && all.length > 2)) && f.dim !== 'width' && f.dim !== 'length') {
        const tops = [...new Set(all.map(o => +worldAABB(o).max[1].toFixed(3)))].sort((a, b) => a - b), rise = tops.slice(1).map((v, i) => v - tops[i]).concat(tops[0])
        const bad = rise.find(v => !close(v, f.value, .08, .015))
        return row('size', f, bad === undefined ? 'matches' : f.dim === 'height' ? 'mismatch' : 'unchecked', `each step rises ${m2(bad ?? rise[0])}, wanted ${m2(f.value)}`, p)
      }
      if (m.arrange?.kind === 'ring' && all.length > 2 && /^(?:diameter|radius|width)$/.test(f.dim ?? '') && f.from > m.at) {
        const c = boxOf(list).center, wide = 2 * all.reduce((n, o) => n + distXZ(o.pos, c), 0) / all.length / (f.dim === 'radius' ? 2 : 1), out = wide + Math.max(...all.map(o => o.size[0])) / (f.dim === 'radius' ? 2 : 1), ok = close(wide, f.value, .08, .05) || close(out, f.value, .08, .05)
        return row('size', f, ok ? 'matches' : close(wide, f.value, .2, .1) ? 'unchecked' : 'mismatch', `the ring is ${m2(wide)} across, wanted ${m2(f.value)}`, p)
      }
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
      // "Four boxes: 40cm, 30cm, 20cm, 10cm" gives one size for each part.
      const sizes = !f.dim && all.length > 1 && all.length === boxes.length ? sizeList(ctx.sentence, all.length) : null
      if (sizes) {
        const have = all.map(o => Math.max(...o.size)).sort((a, b) => a - b), ok = sizes.every((v, i) => close(have[i], v))
        return judge('size', f, ok, `sizes ${have.map(m2).join(', ')}`, `sizes ${have.map(m2).join(', ')}, wanted ${sizes.map(m2).join(', ')}`, p)
      }
      if (bad !== undefined && f.dim === 'height' && f.each !== true && (info?.flat || !info) && all.every(o => !o.dynamic && lowest(o) > .1)) {
        const top = boxOf(list).max[1], ok = close(top, f.value, .06, .05)
        return row('size', f, ok ? 'matches' : close(top, f.value, .15, .15) ? 'unchecked' : 'mismatch', `its top is ${m2(top)} up, wanted ${m2(f.value)}`, { ...p, measured: top, wanted: f.value })
      }
      if (bad !== undefined && all.length > 1 && f.dim !== 'height' && (info?.hollow || info?.open || info?.level)) {
        const thin = Math.min(...all.flatMap(o => [o.size[0], o.size[2]])), inner = boxes.length === 1 ? [spanOf(boxes[0], 0), spanOf(boxes[0], 2)].map(v => v - 2 * thin) : []
        const ok = inner.some(v => close(v, f.value, .06, .05))
        if (ok || got.every(v => close(v, f.value, .35))) return row('size', f, ok ? 'matches' : 'unchecked', `${m2(got[0])} on the outside${inner.length ? `, ${inner.map(m2).join(' by ')} inside` : ''}`, p)
      }
      // Without a word such as "tall", another side may be meant. A few percent more is a rounding, not a mistake.
      if (bad !== undefined && ((!f.dim && boxes.every((bb, i) => [0, 1, 2].some(k => close(spanOf(bb, k), f.value, .08)))) || got.every(v => close(v, f.value, .1)))) return row('size', f, 'unchecked', `measured ${label} ${m2(bad)}, wanted ${m2(f.value)}`, { ...p, measured: bad, wanted: f.value })
      return judge('size', f, bad === undefined, `${label} ${m2(got[0])}`, `measured ${label} ${m2(bad ?? 0)}, wanted ${m2(f.value)}`, { ...p, measured: bad ?? got[0], wanted: f.value })
    }
    if (f.kind === 'mass') {
      const got = whole ? [all.reduce((s, o) => s + (o.mass ?? 0), 0)] : all.map(o => o.mass ?? 0), still = all.filter(o => !o.dynamic)
      if (still.length) return row('mass', f, 'unchecked', 'a fixed part, so its weight has no effect', p)
      const bad = got.find(v => !close(v, f.value, .05, .001))
      if (bad !== undefined && got.every(v => close(v, f.value, .12, .001))) return row('mass', f, 'unchecked', `measured ${+bad.toFixed(3)} kg, wanted ${+f.value.toFixed(3)} kg`, p)
      return judge('mass', f, bad === undefined, `${+got[0].toFixed(3)} kg`, `measured ${bad} kg, wanted ${+f.value.toFixed(3)} kg`, { ...p, measured: bad ?? got[0], wanted: f.value })
    }
    if (f.kind === 'angle') {
      const got = f.turned ? all.map(o => Math.abs(((o.rot?.[1] ?? 0) % 180))) : all.map(slopeOf).filter(v => v != null)
      if (!got.length) return row('angle', f, 'unchecked', 'this shape has no slope Afterimage can measure', p)
      const best = got.reduce((a, b) => Math.abs(a - f.value) <= Math.abs(b - f.value) ? a : b)
      const v = whole ? best : got.find(x => Math.abs(x - f.value) > 2) ?? got[0]
      return judge('angle', f, Math.abs(v - f.value) <= 2, `${v.toFixed(1)}°`, `measured ${v.toFixed(1)}°, wanted ${f.value}°`, { ...p, measured: v, wanted: f.value })
    }
    if (f.kind === 'oneof') { const ok = all.some(o => hueWord(o.color).includes(f.word === 'grey' ? 'gray' : f.word)); return judge('colour', f, ok, `one is ${f.word}`, `none of them is ${f.word}`, p) }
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
    if (f.word === 'round' && all.every(o => /^(?:Ball|Cylinder|Cone)$/.test(o.kind))) return row('word', f, 'matches', 'round', p)
    if (/^(?:identical|same)$/.test(f.word) && all.length > 1 && all.every(o => o.kind === all[0].kind && o.size.every((v, i) => close(v, all[0].size[i])) && close(o.mass ?? 1, all[0].mass ?? 1))) return row('word', f, 'matches', 'the same shape, size and weight', p)
    if (/^(?:second|other|another|first|third)$/.test(f.word) && read.mentions.some(q => q !== m && sameNoun(q.noun, m.noun))) return
    if (f.word === 'strong' && ctx.sys.magnets.length && m.family === 'magnet') return row('word', f, Math.max(...ctx.sys.magnets.map(g => Math.abs(g.strength))) >= 15 ? 'matches' : 'unchecked', `${Math.max(...ctx.sys.magnets.map(g => Math.abs(g.strength)))} N`, p)
    if (/^(?:straight|even|neat|level|solid|plain|single|separate|loose|heavy)$/.test(f.word) && (f.word !== 'straight' || m.arrange?.kind === 'row')) return
    { // A material is only a density here. Say yes when it fits.
      const range = { wooden: [250, 1100], wood: [250, 1100], steel: [6500, 8600], iron: [6500, 8300], metal: [2000, 12000], stone: [1800, 3300], concrete: [1800, 2800], cork: [100, 350], gold: [15000, 20000], rubber: [800, 1700], plastic: [700, 1700], ice: [850, 950], glass: [2100, 3000] }[f.word]
      const per = o => o.density ?? (o.mass ?? 1) / (o.size[0] * o.size[1] * o.size[2] * ({ Ball: Math.PI / 6, Cylinder: Math.PI / 4, Cone: Math.PI / 12, Ramp: .5 }[o.kind] ?? 1))
      if (range && all.every(o => o.dynamic && per(o) >= range[0] && per(o) <= range[1])) return row('word', f, 'matches', `${Math.round(per(all[0]))} kg/m³`, p)
    }
    if (/^(?:wooden|metal|steel|glass|plastic|rubber|stone|concrete|brick)$/.test(f.word)) return row('word', f, 'unchecked', `materials are only a colour and a friction value, so "${f.word}" was not checked`, p)
    row('word', f, 'unchecked', `Afterimage does not measure "${f.text}"`, p)
  }

  // Everyday words get a clear yes, a clear no, and "not checked" for the values in between.
  function quality(m, f, boxes, all, p) {
    const h = Math.min(...boxes.map(b => spanOf(b, 1))), top = Math.min(...boxes.map(b => b.max[1])), big = Math.min(...boxes.map(b => Math.max(...[0, 1, 2].map(k => spanOf(b, k))))), most = Math.max(...boxes.map(b => Math.max(...[0, 1, 2].map(k => spanOf(b, k)))))
    const flat = boxes.map(b => [spanOf(b, 0), spanOf(b, 2)].sort((x, y) => x - y)), mass = Math.min(...all.map(o => o.mass ?? 1)), rough = Math.max(...all.map(o => surfacesOf([o], 'icy')[0]?.grip ?? o.friction ?? .45)), bounce = Math.min(...all.map(o => surfacesOf([o], 'bouncy').length ? Math.max(.95 * !surfacesOf([o], 'bouncy')[0].restitution, surfacesOf([o], 'bouncy')[0].restitution ?? 0) : o.bounce ?? 0))
    const slope = Math.max(0, ...all.map(slopeOf).filter(v => v != null)), held = NOUNS.get(m.noun)?.flat && !NOUNS.get(m.noun)?.wall
    const table = {
      tall: [h >= 1.2, h < .6, `${m2(h)} tall`], high: held ? [top >= 1, top < .5, `top at ${m2(top)}`] : [h >= 1.2, h < .6, `${m2(h)} high`], low: [top <= .8, top > 1.5, `top at ${m2(top)}`], short: [most <= 1, most > 3, `${m2(most)}`],
      long: [flat.every(([a, b]) => b >= 4 || (b >= 1 && b >= 4 * a)), flat.some(([, b]) => b < 1), `${m2(flat[0][1])} long`], wide: [flat.every(x => x[1] >= 2), flat.some(x => x[1] < .8), `${m2(flat[0][1])} wide`], narrow: [flat.every(x => x[0] <= .8), flat.some(x => x[0] > 2), `${m2(flat[0][0])} across`],
      thin: [all.every(o => Math.min(...o.size) <= .15 * Math.max(...o.size)), all.some(o => Math.min(...o.size) > .4 * Math.max(...o.size)), `${m2(Math.min(...all[0].size))} thick`], thick: [all.every(o => Math.min(...o.size) >= .3), all.some(o => Math.min(...o.size) < .12), `${m2(Math.min(...all[0].size))} thick`],
      heavy: [mass >= 3, mass < 1.5, `${+mass.toFixed(3)} kg`], light: [Math.max(...all.map(o => o.mass ?? 1)) <= .5, Math.max(...all.map(o => o.mass ?? 1)) > 2, `${mass} kg`],
      small: [most <= .5, most > 1.2, m2(most)], tiny: [most <= .2, most > .6, m2(most)], little: [most <= .5, most > 1.2, m2(most)], large: [big >= 1, big < .6, m2(big)], big: [big >= 1, big < .6, m2(big)], huge: [big >= 2.5, big < 1.5, m2(big)], giant: [big >= 2.5, big < 1.5, m2(big)],
      icy: [rough <= .1, rough > .2, `friction ${rough}`], slippery: [rough <= .1, rough > .2, `friction ${rough}`], sticky: [surfacesOf(all, 'sticky').length === all.length, !surfacesOf(all, 'sticky').length, surfacesOf(all, 'sticky').length ? 'it holds on to what touches it' : 'an ordinary surface'], bouncy: [bounce >= .7, bounce < .5, `bounciness ${bounce}`], steep: [slope >= 30, slope < 20, `${slope.toFixed(0)}°`],
      fixed: [all.every(o => !o.dynamic), all.some(o => o.dynamic), all.some(o => o.dynamic) ? 'it can move' : 'fixed'], static: [all.every(o => !o.dynamic), all.some(o => o.dynamic), all.some(o => o.dynamic) ? 'it can move' : 'fixed'],
      movable: [all.every(o => o.dynamic), all.some(o => !o.dynamic), all.some(o => !o.dynamic) ? 'it is fixed' : 'movable'], dynamic: [all.every(o => o.dynamic), all.some(o => !o.dynamic), all.some(o => !o.dynamic) ? 'it is fixed' : 'movable'],
      upright: [all.every(o => upTilt(o) < 3), all.some(o => upTilt(o) > 10), 'standing'],
    }[f.word]
    if (!table) return row('quality', f, 'unchecked', `"${f.word}" is not measured`, p)
    const [yes, clear, detail] = table
    // A big book is not a big wall. Refuse only when the size is also on the wrong side for that kind of thing.
    const info = NOUNS.get(m.noun), usual = info?.min && Math.sqrt(info.min * info.max)
    const no = clear && !(/^(?:big|large|tall|long|wide)$/.test(f.word) && (!usual || big >= usual || info.max > 30 * info.min) && big >= .3 || /^(?:short|low|narrow)$/.test(f.word) && usual && most <= 2 * usual)
    row('quality', f, yes ? 'matches' : no ? 'mismatch' : 'unchecked', yes ? detail : no ? `${detail}, which is not ${f.word}` : `${detail}, so "${f.word}" is a matter of opinion`, p)
  }

  function motion(m, f, list, all, p) {
    const w = f.word, joints = [...jointsOf(ctx, list), ...linksOf(ctx, list)], free = all.filter(o => o.dynamic), launched = list.some(x => x.bodies.includes(ctx.actor))
    const height = o => gapUnder(ctx, o)
    if (w === 'tilted') { if (!m.facts.some(x => x.kind === 'angle')) judge('behaviour', f, all.some(o => (slopeOf(o) ?? 0) > 5), `${Math.max(...all.map(o => slopeOf(o) ?? 0)).toFixed(0)}°`, 'it is level', p); return }
    if (w === 'leaning') return read.relations.some(r => r.a === m && r.rel === 'against') ? null : judge('behaviour', f, all.some(o => upTilt(o) > 5), `tilted ${Math.max(...all.map(upTilt)).toFixed(0)}°`, 'it stands straight', p)
    if (w === 'standing') { // only dominoes, bottles and the like can also lie down
      if (/^(?:domino|bottle|pin|skittle|book|pillar|post|pole|cylinder|can|cup|mug|barrel)$/.test(m.noun)) judge('behaviour', f, all.every(o => o.size[1] >= .9 * Math.min(o.size[0], o.size[2]) && upTilt(o) < 10), 'upright', 'it is lying down', p)
      return
    }
    if (w === 'wrecking') {
      const held = joints.some(j => [[j.a, j.b], [j.b, j.a]].some(([x, y]) => { const o = free.find(q => q.id === x), other = ctx.items.find(q => q.id === y); return o && other && worldAABB(other).max[1] > o.pos[1] + .1 }))
      if (joints.length && !held) row('behaviour', f, 'unchecked', 'nothing above holds this wrecking ball', p)
      else if (all.length && Math.max(...all.map(o => o.size[0])) < .35) row('shape', f, 'unchecked', `only ${m2(Math.max(...all.map(o => o.size[0])))} across, small for a wrecking ball`, p)
      if (!joints.length) row('behaviour', f, 'unchecked', 'a wrecking ball normally hangs, and this one does not', p); return }
    if (w === 'hanging' && !free.length && read.relations.some(r => r.a === m && r.rel === 'between')) return row('behaviour', f, 'unchecked', 'it is not clear what hangs here', p)
    if (w === 'hanging' && !free.length && all.every(o => ctx.items.some(q => !all.includes(q) && !q.dynamic && lowest(q) >= o.pos[1] && aabbGap(worldAABB(o), worldAABB(q)) < .05))) return row('behaviour', f, 'unchecked', 'it is fixed under the part above it and cannot swing', p)
    if (w === 'hanging') return judge('behaviour', f, free.length > 0 && joints.some(j => [[j.a, j.b], [j.b, j.a]].some(([x, y]) => { const o = free.find(q => q.id === x), other = ctx.items.find(q => q.id === y); return o && other && worldAABB(other).max[1] > o.pos[1] + .1 })) && free.some(o => height(o) > .02 || joints.some(j => { const q = ctx.items.find(x => x.id === (j.a === o.id ? j.b : j.b === o.id ? j.a : null)); return q?.dynamic && q.pos[1] < o.pos[1] && height(q) > .02 })), 'hangs from a joint above it', !free.length ? 'it is fixed in place, not hanging' : 'nothing above holds it with a joint', p)
    if (w === 'swinging' && read.phrases.some(q => q.type === 'path' && q.of === m)) return
    if (w === 'swinging') return judge('behaviour', f, free.length > 0 && joints.length > 0, 'turns on a joint', !free.length ? 'it is fixed and cannot swing' : 'it has no joint to swing on', p)
    if (w === 'spinning') return judge('behaviour', f, free.some(o => (o.spin ?? []).some(v => Math.abs(v) > .2)) || (joints.some(j => j.type === 'hinge') && free.length > 0), 'can spin', 'nothing makes it spin', p)
    if (w === 'falling') return judge('behaviour', f, free.length > 0 && free.some(o => height(o) > .2), 'starts in the air', free.length ? 'it is already resting' : 'it is fixed and cannot fall', p)
    if (w === 'floating' && ctx.sys.water.length && read.mentions.some(q => q.family === 'water')) {
      const o = free[0], pool = o && ctx.sys.water.find(v => [0, 2].every(k => Math.abs(o.pos[k] - v.center[k]) < v.size[k] / 2) && lowest(o) < v.center[1] + v.size[1] / 2 + .1)
      if (!o) return row('behaviour', f, 'mismatch', 'it is fixed and cannot float', p)
      if (!pool) return row('behaviour', f, 'mismatch', 'it is not in the water', p)
      const fill = { Ball: Math.PI / 6, Cylinder: Math.PI / 4, Cone: Math.PI / 12, Ramp: .5 }[o.kind] ?? 1, per = o.density ?? (o.mass ?? 1) / (fill * o.size[0] * o.size[1] * o.size[2])
      return judge('behaviour', f, per < .98 * pool.density, `lighter than the water (${Math.round(per)} against ${pool.density} kg/m³)`, `it is heavier than the water (${Math.round(per)} against ${pool.density} kg/m³) and sinks`, p)
    }
    if (w === 'floating') return judge('behaviour', f, all.some(o => height(o) > .1), 'off the floor', 'it rests on something', p)
    if (w === 'rolling') return launched || free.some(mover) || read.relations.some(r => r.a === m && r.rel === 'slope') ? judge('behaviour', f, free.length > 0 && free.every(o => ['Ball', 'Cylinder'].includes(o.kind)), 'free to roll', free.length ? `a ${free[0].kind.toLowerCase()} does not roll` : 'it is fixed', p) : row('behaviour', f, 'mismatch', 'nothing makes it roll', p)
    const path = read.phrases.find(q => q.type === 'path' && q.of === m)
    if (!free.length) return row('behaviour', f, 'mismatch', 'it is fixed and never moves', p)
    if (path) {
      if (path.done) return
      path.done = true
      const walk = ctx.sys.agents.find(a => all.some(o => o.id === a.body))
      if (!walk) return row('behaviour', path, joints.length || all.some(mover) ? 'unchecked' : 'mismatch', joints.length || all.some(mover) ? 'it can move, but Afterimage did not check how' : 'nothing makes it move', p)
      if (walk.type !== 'patrol') return row('behaviour', path, 'unchecked', `it moves as a "${walk.type}"`, p)
      const axis = typeof walk.axis === 'string' ? 'xyz'.indexOf(walk.axis) : walk.axis ?? 2, up = path.word === 'up and down'
      if (up || axis === 1) return judge('behaviour', path, up === (axis === 1), 'moves up and down', up ? 'it does not move up and down' : 'it moves up and down', p)
      if (!/side|left/.test(path.word)) return row('behaviour', path, 'matches', 'moves back and forth', p)
      const aim = read.mentions.filter(q => q !== m && bodies(q).length && !bodies(q).includes(ctx.actor)).map(q => boxOf(things(q)).center).at(-1), dx = aim && ctx.actor ? Math.abs(aim[0] - ctx.actor.pos[0]) : 1, dz = aim && ctx.actor ? Math.abs(aim[2] - ctx.actor.pos[2]) : 0
      const along = axis === 0 ? dx > 3 * dz : dz > 3 * dx, over = axis === 0 ? dz > 3 * dx : dx > 3 * dz
      return row('behaviour', path, over ? 'matches' : along ? 'mismatch' : 'unchecked', over ? 'moves across the way of the launch' : along ? 'it moves along the way of the launch, not from side to side' : 'the direction is not clear', p)
    }
    if (free.length && ctx.sys.surfaces.some(q => q.type === 'conveyor' && ctx.items.some(o => o.id === q.part && evaluateRelation('on', [free[0]], [o], []).ok))) return row('behaviour', f, 'matches', 'carried by the belt', p)
    if (free.length && ctx.sys.water.some(w => Math.hypot(...(w.current ?? [0, 0, 0])) > .02)) return row('behaviour', f, 'unchecked', 'the current may move it', p)
    if (!launched && !all.some(mover) && !joints.length && !/mov|patrol|oscillat|shuttl|travel/i.test(f.text)) return row('behaviour', f, 'unchecked', 'nothing in the scene makes it move by itself', p)
    judge('behaviour', f, launched || all.some(mover) || joints.length > 0, launched ? 'it is the object you launch' : 'moves by itself', 'nothing makes it move', p)
  }

  // A part in mid-air that the sentence does not explain.
  function restingCheck(m, all, p) {
    if (all.some(o => ctx.sys.agents.some(q => q.body === o.id))) return // a mover carries it
    const info = NOUNS.get(m.noun), said = [m.text, ...m.facts.map(f => f.text), ...read.relations.filter(r => r.a === m).map(r => r.rel)].join(' ')
    if (/hang|swing|fall|float|fly|above|over|air|suspend|swung|drop|across|throw/.test(said) || info?.joint || jointsOf(ctx, [{ bodies: all }]).length || linksOf(ctx, [{ bodies: all }]).length) return
    if (ctx.sys.water.some(v => all.every(o => [0, 2].every(k => Math.abs(o.pos[k] - v.center[k]) < v.size[k] / 2)))) return
    if (ctx.sys.triggers.some(t => (t.do ?? []).some(d => d.action === 'release' && all.some(o => o.id === d.target)))) return // held until then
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
    if (!d.apart && rows.slice(before).some(x => x.status === 'mismatch') && d.alt && things(d.alt).length) {
      const first = rows.splice(before)
      distance({ ...d, a: d.alt })
      const other = rows.splice(before)
      if (other.some(x => x.status === 'mismatch') || !other.length) rows.push(...first)
      else if (d.floor || d.rel === 'above') rows.push(...other)
      else rows.push({ ...first[0], status: 'unchecked', detail: `${first[0].detail}. It fits ${d.alt.noun} instead` })
    }
  }

  function relation(r) {
    const text = read.tokens.slice(Math.min(r.a?.at ?? r.from, r.from), Math.max(r.b?.to ?? 0, r.b2?.to ?? 0, r.to)).map(x => x.t).join(' ')
    const at = { ...r, text: [r.a?.noun, r.text === 'with' ? 'with' : r.text, r.b && !r.spot ? r.b.noun : null, r.b2 && `and ${r.b2.noun}`].filter(Boolean).join(' ').slice(0, 90) || text }
    const b = [...bodies(r.b)], b2 = bodies(r.b2), p = { parts: [...ids(r.a), ...ids(r.b)], relation: r.rel }
    const tied = [r.b, r.a].find(m => m && (m.family === 'rope' || m.family === 'spring'))
    if (tied) { if (tied === r.b && tied.links?.length && !tied.heldBy) heldBy(tied, r, at); return }
    if ([r.a, r.b].some(m => m?.family === 'water') && r.rel === 'with') return
    if (r.b?.gap || NOUNS.get(r.a?.noun)?.gap) return
    if (NOUNS.get(r.b?.noun)?.gap) {
      const hole = things(r.b).find(x => x.openings.length)?.openings[0], a = bodies(r.a), wall = read.relations.find(q => q.a === r.b && q.rel === 'between')
      const at0 = hole ? [(hole.xMin + hole.xMax) / 2, 0, (hole.zMin + hole.zMax) / 2] : wall && bodies(wall.b).length > 1 ? groupAABB(bodies(wall.b)).center : null
      if (r.rel === 'with') return
      if (!at0 || !a.length || !ctx.actor || !/^(?:behind|in_front_of)$/.test(r.rel)) return row('placement', at, 'unchecked', `Afterimage does not measure "${r.text}" for a gap`)
      const f = [at0[0] - ctx.actor.pos[0], at0[2] - ctx.actor.pos[2]], len = Math.hypot(...f) || 1, along = Math.min(...a.map(o => ((o.pos[0] - ctx.actor.pos[0]) * f[0] + (o.pos[2] - ctx.actor.pos[2]) * f[1]) / len)) - len, ok = r.rel === 'behind' ? along > .05 : along < -.05
      return judge('placement', at, ok, `${m2(Math.abs(along))} ${r.rel === 'behind' ? 'behind' : 'in front of'} it`, `it is not ${r.text} the gap`, { parts: ids(r.a) })
    }
    if (!r.a || !things(r.a).length || (r.b && !things(r.b).length)) return // the missing object is already reported
    if (/^(?:approaching|toward|towards|into|facing|aimed at|pointing at|heading for)$/.test(r.rel) && b.length) {
      const carried = ctx.sys.surfaces.find(q => q.type === 'conveyor' && bodies(r.a).some(o => o.id === q.part || evaluateRelation('on', [o], ctx.items.filter(x => x.id === q.part), []).ok))
      if (carried && /^(?:approaching|towards?|into|heading for)$/.test(r.rel)) {
        const host = ctx.items.find(o => o.id === carried.part), yaw = (host.rot?.[1] ?? 0) * RAD, [x, , z] = carried.direction, g = groupAABB(b).center, d = [g[0] - host.pos[0], g[2] - host.pos[2]]
        const c = Math.sign(carried.speed || 1) * ((x * Math.cos(yaw) + z * Math.sin(yaw)) * d[0] + (z * Math.cos(yaw) - x * Math.sin(yaw)) * d[1]) / (Math.hypot(...d) || 1)
        return row('placement', at, c > .7 ? 'matches' : c < -.2 ? 'mismatch' : 'unchecked', c > .7 ? 'the belt carries it there' : 'the belt carries it another way', p)
      }
      const inLine = m => { const x = boxOf(things(m)), y = groupAABB(b), k = Math.abs(x.center[0] - y.center[0]) >= Math.abs(x.center[2] - y.center[2]) ? 2 : 0; return bodies(m).length && x.min[k] < y.max[k] && x.max[k] > y.min[k] }
      const ok = [r.a, r.alt].some(m => m && m !== r.b && things(m).length && inLine(m))
      return row('placement', at, ok ? 'matches' : 'unchecked', ok ? 'straight ahead of it' : `it is not straight ahead, so "${r.text}" was not confirmed`, p)
    }
    if (/^towards?$|^to$/.test(r.rel) && read.phrases.some(q => q.type === 'connect' || (q.type === 'slope' && q.of === r.a))) return
    if (r.unknown || r.rel === 'at_unknown') return row('placement', at, 'unchecked', `Afterimage does not measure "${r.text}"`, p)
    const test = m => place(r, m, b, b2)
    let res = test(r.a)
    if (!res) return
    if (res.ok === false && r.alt && things(r.alt).length && r.alt !== r.b) { const other = test(r.alt); if (other?.ok) res = other; else if (r.rel === 'above') res = { ok: null, detail: `${res.detail}, but it is not clear what is meant to be above` } }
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
  // "hangs from a beam on a rope": the rope must join the two.
  function heldBy(m, r, at) {
    m.heldBy = true
    const near = read.relations.filter(q => q !== r && /^(?:from|attached|below|joined)$/.test(q.rel) && q.a && q.b && things(q.a).length && things(q.b).length).at(-1)
    const a = near ? near.a : r.a, own = new Set(bodies(a).map(o => o.id)), to = near ? new Set(bodies(near.b).map(o => o.id)) : null
    if (!own.size) return
    const hit = m.links.some(l => (own.has(l.a) && (!to || to.has(l.b))) || (own.has(l.b) && (!to || to.has(l.a))))
    judge('placement', { ...at, text: `${a.noun} ${r.text} ${m.noun}` }, hit, `the ${m.noun} holds it`, `the ${m.noun} does not hold the ${a.noun}${near ? ` on the ${near.b.noun}` : ''}`)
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
        if (r.b.family === 'water') return place({ ...r, rel: 'in' }, m, b, b2)
        if (a.some(o => b.includes(o))) return { ok: null, detail: 'one is a part of the other' }
        if (info?.wall && !ownRest(a, b).ok) { const side = a.every(o => b.some(q => aabbGap(worldAABB(o), worldAABB(q)) < .05)); return { ok: side, detail: side ? 'fixed to its side' : 'it does not touch it' } }
        return info?.steps || info?.slope ? rel('on_slope') : ownRest(a, b)
      case 'slope': return info?.slope || info?.steps || b.some(o => (slopeOf(o) ?? 0) > 5) ? rel('on_slope') : { ok: null, detail: `"${r.b.noun}" has no slope to follow` }
      case 'in_front_of': case 'behind':
        if (m && things(m).some(x => x.bodies.includes(ctx.actor))) return { ok: null, detail: 'front and behind are seen from the launch object itself' }
        if (b.includes(ctx.actor)) return { ok: null, detail: 'the launch object has no front' }
        return rel(r.rel)
      case 'next_to': case 'near': { const gap = aabbGap(groupAABB(a), groupAABB(b)); if (gap > (r.rel === 'near' ? 2 : 1.2) && gap <= (r.rel === 'near' ? 5 : 3.5)) return { ok: null, detail: `${m2(gap)} away, so "${r.text ?? r.rel}" is a matter of opinion` } }
        if (r.rel === 'near') return rel('near', b, { maxGap: 2 })
        return rel('next_to', b, { maxGap: Math.max(1.2, Math.min(1.2, .8 * Math.max(...a.concat(b).map(o => Math.max(o.size[0], o.size[2]))))) })
      case 'touching': return rel('next_to', b, { maxGap: .03 })
      case 'between': return b.length > 1 || b2.length ? rel('between', !b2.length && b.length > 1 ? [b[0]] : b, {}) && betweenAll(a, b, b2) : { ok: null, detail: 'two ends are needed' }
      case 'inside': case 'in': case 'outside':
        if (r.b?.family === 'water') { const w = worldAABB(b[0]), ok = a.every(o => [0, 2].every(k => o.pos[k] > w.min[k] && o.pos[k] < w.max[k]) && lowest(o) < w.max[1] + .05); return { ok: r.rel === 'outside' ? !ok : ok, detail: ok ? 'in the water' : 'not in the water' } }
        if (r.rel === 'in' && info?.flat && !info.wall) { const x = ownRest(a, b); return x.ok || info.level ? x : { ok: null, detail: `Afterimage does not measure "in" for a ${r.b.noun}` } }
        if (info?.hollow || info?.open || r.b?.arrange || b.length > 1 || r.rel !== 'in') { const res = rel(r.rel === 'in' ? 'inside' : r.rel); return res }
        return { ok: null, detail: `Afterimage does not measure "in" for a ${r.b?.noun}` }
      case 'above': case 'below': return rel(r.rel)
      case 'across': return b.length < 2 ? { ok: null, detail: 'two supports are needed to check this' } : rel('across')
      case 'against': return m.facts.some(f => f.word === 'leaning') ? rel('leaning_on') : rel('next_to', b, { maxGap: .06 })
      case 'around': { const c = groupAABB(b).center, turns = a.map(o => Math.atan2(o.pos[2] - c[2], o.pos[0] - c[0]) * deg).sort((x, y) => x - y); const gap = Math.max(...turns.map((x, i) => (turns[(i + 1) % turns.length] - x + 360) % 360)); return { ok: a.length > 2 && gap < 190, detail: a.length > 2 && gap < 190 ? 'on all sides' : 'not on all sides' } }
      case 'opposite_sides': {
        if (a.length < 2) return { ok: null, detail: 'two things are needed for two sides' }
        const c = groupAABB(b), slim = Math.min(spanOf(c, 0), spanOf(c, 2)) < .4 * Math.max(spanOf(c, 0), spanOf(c, 2)), k = spanOf(c, 0) <= spanOf(c, 2) ? 0 : 2, side = v => v.map(o => Math.sign(o.pos[k] - c.center[k])), both = q => new Set(side(q).filter(Boolean)).size === 2, other = a.map(o => Math.sign(o.pos[2 - k] - c.center[2 - k]))
        return { ok: both(a) || (!slim && new Set(other).size === 2) ? true : false, detail: both(a) || (!slim && new Set(other).size === 2) ? 'one on each side' : 'they are not on opposite sides' }
      }
      case 'at_other_side': { // on the side away from the launch object
        const x = ctx.actor && b.length ? evaluateRelation('behind', a, b, [], { actor: ctx.actor, items: ctx.items }) : null
        if (x?.ok) return { ok: true, detail: 'behind it' }
        const g = b.length ? groupAABB(b).center : null, near = g && ctx.actor && a.every(o => distXZ(o.pos, ctx.actor.pos) < distXZ(g, ctx.actor.pos))
        return { ok: near ? false : null, detail: near ? 'it is on the near side' : 'which side is the other one is not clear' }
      }
      case 'at_near_end': { const g = boxOf(things(r.b)), k = spanOf(g, 0) >= spanOf(g, 2) ? 0 : 2, s = Math.sign(g.center[k] - (ctx.actor?.pos[k] ?? 0)) || 1, along = s * (a[0].pos[k] - g.center[k]) / (spanOf(g, k) / 2); return { ok: along < -.5 ? true : along > .2 ? false : null, detail: along < -.5 ? 'at the near end' : 'not at the near end' } }
      case 'joined': case 'attached': case 'from': {
        const mine = new Set(a.map(o => o.id)), its = new Set(b.map(o => o.id)), hop = [...ctx.sys.joints, ...ctx.sys.links].some(j => (mine.has(j.a) && its.has(j.b)) || (mine.has(j.b) && its.has(j.a)))
        if (info?.open) return { ok: openingFor(r.b, b) || things(r.b).some(x => x.openings.length) ? null : false, detail: openingFor(r.b, b) ? 'the opening is there, but Afterimage does not check what it joins' : `no ${r.b.noun} was built` }
        if (hop) return { ok: true, detail: 'they are joined' }
        if (r.rel === 'from' && ownRest(a, b).ok) return { ok: true, detail: 'it starts on it' }
        if (r.rel === 'from' && !m.facts.some(f => f.word === 'hanging')) return { ok: null, detail: 'not measured' }
        return b.some(o => a.some(q => aabbGap(worldAABB(o), worldAABB(q)) < .03)) && (r.rel !== 'from' || a.every(o => !o.dynamic)) ? { ok: null, detail: 'they touch, but no joint holds them' } : { ok: false, detail: `no joint connects it to the ${r.b.noun}` }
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
      case 'at_top': if (info?.slope && b.length === 1 && a.every(o => { const q = groupAABB(b), g = aabbGap(worldAABB(o), q); return g >= .15 && g < .6 && lowest(o) > q.min[1] + .7 * spanOf(q, 1) })) return { ok: null, detail: 'a little above the top, not on it' }
        return info?.slope && b.length === 1 ? { ok: a.some(o => { const q = groupAABB(b); return (lowest(o) > q.min[1] + .7 * spanOf(q, 1) || o.pos[1] - Math.min(...o.size) / 2 > q.min[1] + .7 * spanOf(q, 1)) && aabbGap(worldAABB(o), q) < .15 }), detail: `lowest point at ${m2(Math.min(...a.map(lowest)))}` } : rel('at_top_of')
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
    const o = r.rel === 'at_middle' && a.length > 1 ? { ...a[0], pos: groupAABB(a).center } : a[0], along = (o.pos[axis] - mid) / Math.max(half, .01), from = ctx.actor ? Math.sign(mid - ctx.actor.pos[axis]) || 1 : 1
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
      const ring = d.floor && list.flatMap(x => x.openings).find(q => q.axis === 1)
      if (d.floor && (ring || (a.every(o => !o.dynamic) && Math.min(...a.map(lowest)) < .05))) { // the rim of a hoop, or the top of something that stands
        const v = ring ? ring.plane : boxOf(list).max[1], ok = close(v, d.value, .06, .08)
        return row('distance', d, ok ? 'matches' : ring && !close(v, d.value, .12, .15) ? 'mismatch' : 'unchecked', `${ring ? 'the opening' : 'its top'} is at ${m2(v)}, wanted ${m2(d.value)}`, { ...p, measured: v, wanted: d.value })
      }
      const up = d.floor ? Math.min(...a.map(lowest)) : d.rel === 'above' ? boxOf(list).min[1] - boxOf(things(d.b)).max[1] : boxOf(things(d.b)).min[1] - boxOf(list).max[1]
      const centre = d.floor ? boxOf(list).center[1] : Math.abs(boxOf(list).center[1] - boxOf(things(d.b)).center[1])
      if (!close(up, d.value, .06, .08) && !close(centre, d.value, .06, .08) && close(up, d.value, .15, .12)) return row('distance', d, 'unchecked', `measured ${m2(up)}, wanted ${m2(d.value)}`, p)
      return judge('distance', d, close(up, d.value, .06, .08) || close(centre, d.value, .06, .08), `${m2(up)} ${d.rel ?? 'above the floor'}`, `measured ${m2(up)}, wanted ${m2(d.value)}`, { ...p, measured: up, wanted: d.value })
    }
    if (d.apart && d.a.clusters) return row('distance', d, 'unchecked', 'Afterimage does not measure how far apart groups are', p)
    const verdict = (main, other, name, more = {}) => {
      const tight = Math.max(.05, .1 * d.value), open = list.length && NOUNS.get(d.a.noun)?.open ? .5 : 0
      const ok = Math.abs(main - d.value) <= Math.max(tight, open), loose = Math.abs(main - d.value) <= Math.max(.1, .13 * d.value) || other.some(v => Math.abs(v - d.value) <= tight)
      const also = other.filter(v => Math.abs(v - main) > .02).map(m2)
      row('distance', d, ok ? 'matches' : loose ? 'unchecked' : 'mismatch', ok ? `${m2(main)} ${name}` : loose ? `${m2(main)} ${name}${also.length ? `, or ${also.join(' or ')} measured another way` : ''}. You asked for ${m2(d.value)}` : `measured distance ${main.toFixed(2)} m ${name}, wanted ${m2(d.value)}`, { ...p, ...more, measured: main, wanted: d.value })
      return ok
    }
    // Centre to centre, unless that number is too small for things of this size. Then the free gap is meant.
    if (d.apart) {
      const from = d.a.joined ?? read.mentions.findLast(m => m.index < d.a.index && things(m).length), all = list.length > 1 ? list : [...(from ? things(from) : []), ...list]
      const c = all.filter(x => x.bodies.length).map(x => boxOf([x]))
      if (c.length < 2) return row('distance', d, 'unchecked', 'there are not two things to measure between', p)
      const axis = [0, 2].map(k => Math.max(...c.map(x => x.center[k])) - Math.min(...c.map(x => x.center[k]))), k = axis[0] >= axis[1] ? 0 : 2
      c.sort((x, y) => x.center[k] - y.center[k])
      const each = c.slice(1).map((x, i) => [distXZ(x.center, c[i].center), aabbGap(x, c[i])]), wide = Math.max(...c.map(x => spanOf(x, k)))
      const pick = wide >= d.value || (each.length === 1 && wide > .5 * d.value) ? 1 : 0, worst = each.reduce((x, y) => Math.abs(y[pick] - d.value) > Math.abs(x[pick] - d.value) ? y : x)
      return verdict(worst[pick], [worst[1 - pick]], 'apart')
    }
    // "6 m away" is measured from the launch object, unless the sentence names something else.
    const before = read.mentions.findLast(m => m.index < d.a.index && things(m).length), launched = ctx.actor && list.some(x => x.bodies.includes(ctx.actor))
    const ref = d.b ?? (ctx.actor && !launched ? 'actor' : before ?? read.mentions.find(m => m !== d.a && things(m).length))
    if (!ref) return row('distance', d, 'unchecked', 'there is nothing to measure from', p)
    const to = ref === 'actor' ? [{ id: ctx.actor.id, bodies: [ctx.actor], openings: [] }] : things(ref), name = `from ${ref === 'actor' ? ctx.actor.name : ref.noun}`
    if (to.some(x => list.includes(x))) return row('distance', d, 'unchecked', 'both ends are the same part', p)
    const centres = point(list).flatMap(x => point(to).map(y => distXZ(x, y))), solid = l => l.filter(x => x.bodies.length), other = []
    if (!centres.length) return row('distance', d, 'unchecked', 'there is nothing to measure from', p)
    if (solid(list).length && solid(to).length) other.push(aabbGap(boxOf(solid(list)), boxOf(solid(to))))
    // A long row can be meant by its nearest part.
    if (list.length > 1 && solid(list).length) other.push(Math.min(...solid(list).flatMap(x => point(to).map(y => distXZ(boxOf([x]).center, y)))))
    // From the edge of a pool or a hall, not from its middle.
    if (other.length && solid(list).length && solid(to).length) {
      const x = boxOf(solid(list)), y = boxOf(solid(to)), k = Math.abs(x.center[0] - y.center[0]) >= Math.abs(x.center[2] - y.center[2]) ? 0 : 2
      if (Math.max(spanOf(x, k), spanOf(y, k)) >= d.value && Math.abs(other[0] - d.value) <= Math.max(.05, .1 * d.value)) return verdict(other[0], centres, `${name}, edge to edge`)
    }
    const ok = verdict(centres.reduce((x, y) => Math.abs(y - d.value) < Math.abs(x - d.value) ? y : x), other, name)
    if (ok && d.rel === 'in_front_of' && to.some(x => x.bodies.includes(ctx.actor))) return
    if (ok && d.rel && d.b) { const r = place({ rel: d.rel, b: d.b, text: d.rel }, d.a, bodies(d.b), []); if (r) row('placement', d, r.ok == null ? 'unchecked' : r.ok ? 'matches' : 'mismatch', r.detail, p) }
  }

  phraseRows()
  // What is left of the phrases about working parts: buttons, timers, launch pads, slopes.
  function phraseRows() {
    const trig = ctx.sys.triggers, acts = (t, m) => { const own = new Set(bodies(m).map(o => o.id)), joint = new Set(ctx.sys.joints.filter(j => own.has(j.a) || own.has(j.b)).map(j => j.id)); return (t.do ?? []).some(d => own.has(d.target) || joint.has(d.target)) }
    const has = m => m && things(m).length
    for (const q of read.phrases) {
      if (q.done || /^(?:path|form|press|connect|spacing|sides)$/.test(q.type)) { if (q.type === 'connect' && !q.done) connect(q); if (q.type === 'path' && !q.done && !q.of) row('word', q, 'unchecked', `Afterimage does not measure "${q.text}"`); continue }
      const not = why => row('behaviour', q, 'unchecked', why ?? `Afterimage does not measure "${q.text}"`)
      if (q.type === 'touch' || q.type === 'does') {
        const later = q.type === 'touch' ? q.next ?? read.mentions.filter(m => /^(?:button|switch|plate|lever|pad|target)$/.test(m.noun)).at(-1) : q.of, moved = q.type === 'touch' ? q.of : q.next
        if (!has(later) || !has(moved)) { not(); continue }
        const parts = new Set(bodies(later).map(o => o.id)), t = trig.filter(t => t.when?.type === 'touch' && parts.has(t.when.target))
        row('behaviour', q, t.some(t => acts(t, moved)) ? 'matches' : 'mismatch', t.some(t => acts(t, moved)) ? `touching the ${later.noun} sets off the ${moved.noun}` : t.length ? `touching the ${later.noun} does something else, not to the ${moved.noun}` : `touching the ${later.noun} does nothing`)
        continue
      }
      if (q.type === 'after') {
        const m = [q.of, q.of && read.relations.find(r => r.b === q.of)?.a, ...read.mentions].find(m => m && trig.some(t => t.when?.type === 'time' && acts(t, m))), timers = trig.filter(t => t.when?.type === 'time')
        if (!timers.length) { row('behaviour', q, 'mismatch', 'nothing in the scene waits for a time'); continue }
        if (!m) { not('a timer is there, but it is not clear what it sets off'); continue }
        const v = timers.find(t => acts(t, m)).when.at, ok = close(v, q.value, .05, .06)
        row('behaviour', q, ok ? 'matches' : 'mismatch', `the ${m.noun} is set off at ${v} s, wanted ${q.value} s`); continue
      }
      if (q.type === 'launch') {
        if (!has(q.of)) { not(); continue }
        const v = surfacesOf(bodies(q.of), 'bouncy')[0]?.launch
        row('behaviour', q, v == null ? 'mismatch' : close(v, q.value, .08, .1) ? 'matches' : close(v, q.value, .2, .1) ? 'unchecked' : 'mismatch', v == null ? `the ${q.of.noun} throws nothing: it is an ordinary part` : `it throws things off at ${v} m/s, wanted ${+q.value.toFixed(2)}`); continue
      }
      if (q.type === 'slope') { slopeWay(q, not); continue }
      if (q.type === 'ratio') {
        if (!has(q.of) || !has(q.next)) { not(); continue }
        const mass = /heav/.test(q.word), of = m => mass ? bodies(m).reduce((n, o) => n + (o.mass ?? 0), 0) : /tall|high/.test(q.word) ? spanOf(boxOf(things(m)), 1) : Math.max(...bodies(m).flatMap(o => o.size)), v = of(q.of) / of(q.next)
        if (!Number.isFinite(v) || (mass && [...bodies(q.of), ...bodies(q.next)].some(o => !o.dynamic))) { not(); continue }
        row(mass ? 'mass' : 'size', q, close(v, q.value, .08, .01) ? 'matches' : close(v, q.value, .2, .01) ? 'unchecked' : 'mismatch', `${+v.toFixed(2)} times, wanted ${q.value}`); continue
      }
      if (q.type === 'facing') { // two flat things, one opposite the other
        const all = q.of ? things(q.of).filter(x => x.bodies.length) : [], n = x => { const g = boxOf([x]); return spanOf(g, 0) <= spanOf(g, 2) ? 0 : 2 }
        if (all.length !== 2) { not(); continue }
        const d = [0, 2].map(k => Math.abs(boxOf([all[0]]).center[k] - boxOf([all[1]]).center[k])), k = d[0] > d[1] ? 0 : 2
        row('placement', q, all.every(x => n(x) === k) ? 'matches' : 'unchecked', all.every(x => n(x) === k) ? 'opposite each other' : 'Afterimage cannot tell which way they face'); continue
      }
      if (q.type === 'nextto') { q.of ??= q.next; q.type = 'beside' }
      if (q.type === 'beside') {
        const all = q.of ? [...things(q.of), ...(q.of.joined ? things(q.of.joined) : [])].filter(x => x.bodies.length) : []
        if (all.length < 2) { not(); continue }
        const gap = Math.max(...all.map(x => Math.min(...all.filter(y => y !== x).map(y => aabbGap(boxOf([x]), boxOf([y]))))))
        row('placement', q, gap <= 1 ? 'matches' : gap <= 3 ? 'unchecked' : 'mismatch', `${m2(gap)} between them`); continue
      }
      if (q.type === 'further') {
        const from = q.of && read.mentions.findLast(m => m.index < q.of.index && has(m) && !bodies(m).includes(ctx.actor))
        if (!has(q.of) || !from || !ctx.actor) { not(); continue }
        const d = m => distXZ(boxOf(things(m)).center, ctx.actor.pos); judge('placement', q, d(q.of) > d(from) + .05, `farther than the ${from.noun}`, `it is not farther than the ${from.noun}`); continue
      }
      // A spring or a rope that is not in the scene is already reported.
      if (/^(?:break|stiffness)$/.test(q.type) && read.mentions.some(m => /^(?:rope|spring)$/.test(m.family ?? '') && !m.links?.length)) continue
      not()
    }
  }
  function connect(q) {
    const [a, b] = q.after, m = q.of
    if (!m?.links?.length || !a || !b) return m?.links && row('behaviour', q, 'unchecked', `Afterimage could not read what "${q.text}" joins`)
    const x = new Set(bodies(a).map(o => o.id)), y = new Set(bodies(b).map(o => o.id))
    judge('placement', q, m.links.some(l => (x.has(l.a) && y.has(l.b)) || (x.has(l.b) && y.has(l.a))), `joins the ${a.noun} and the ${b.noun}`, `it does not join the ${a.noun} and the ${b.noun}`)
  }
  // Which way a ramp or a staircase goes down, against what it should lead to.
  function slopeWay(q, not) {
    const m = q.of, all = bodies(m)
    if (!all.length) return not()
    const r = read.relations.find(r => r.a === m && /^(?:toward|towards|to|into|facing)$/.test(r.rel)), to = r && things(r.b).length ? boxOf(things(r.b)).center : null, info = NOUNS.get(m.noun), c = boxOf(things(m)).center
    let low = null
    if (all.length > 2 && (info?.steps || m.noun === 'step')) { const s = [...all].sort((a, b) => worldAABB(a).max[1] - worldAABB(b).max[1]); low = [s[0].pos[0] - s.at(-1).pos[0], s[0].pos[2] - s.at(-1).pos[2]] }
    else if (all.length === 1 && all[0].kind === 'Ramp' && upTilt(all[0]) < 1) { const yaw = (all[0].rot?.[1] ?? 0) * RAD; low = [Math.cos(yaw), -Math.sin(yaw)] }
    if (!low) return not('Afterimage cannot tell which way this goes down')
    const down = /^down/.test(q.word), way = to ? [to[0] - c[0], to[2] - c[2]] : ctx.actor ? [c[0] - ctx.actor.pos[0], c[2] - ctx.actor.pos[2]] : null
    if (!way) return not()
    const v = (low[0] * way[0] + low[1] * way[1]) / (Math.hypot(...low) * Math.hypot(...way) || 1) * (down ? 1 : -1), end = to ? r.b.noun : 'far end'
    if (v < -.4 && !to && all.length === 1) return not('up or down depends on which end you start from')
    row('placement', q, v > .4 ? 'matches' : v < -.4 ? 'mismatch' : 'unchecked', v > .4 ? `goes ${q.word} towards the ${end}` : v < -.4 ? `it goes ${down ? 'up' : 'down'} towards the ${end}` : 'the direction is not clear')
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
    if (!read.winds.length) { if (loose.length && (read.phrases.some(q => /^(?:launch|belt|current)$/.test(q.type)) || /\b(?:wind|windy|breeze|gusts?|draught|draft|blow(?:s|n|ing)?|fan|updraft)\b/i.test(ctx.sentence))) row('wind', { text: 'force field' }, 'unchecked', 'a force field pushes things here'); else if (loose.length) row('wind', { text: 'wind' }, 'mismatch', 'a force field pushes things, but your sentence does not mention one'); return }
    // Where things are and where the launch goes.
    const area = groupAABB(read.mentions.flatMap(bodies).concat(ctx.actor ? [ctx.actor] : []).filter(Boolean).length ? read.mentions.flatMap(bodies).concat(ctx.actor ?? []) : ctx.items)
    for (const w of read.winds) {
      if (w.none) { judge('wind', w, !loose.length, 'no wind', 'there is a wind field'); continue }
      const live = loose.filter(f => [0, 1, 2].every(k => Math.abs(f.center[k] - area.center[k]) <= f.size[k] / 2 + spanOf(area, k) / 2 + .2))
      if (!live.length) { row('wind', w, 'mismatch', loose.length ? 'the wind zone does not reach the scene' : 'there is no wind in the scene'); continue }
      const f = live.reduce((a, b) => Math.hypot(...a.acceleration) >= Math.hypot(...b.acceleration) ? a : b), size = Math.hypot(...f.acceleration), [x, y, z] = f.acceleration
      if (size < (w.strong ? 2 : .4) || (w.gentle && size > 6)) { row('wind', w, 'mismatch', `the wind only pushes at ${+size.toFixed(2)} m/s², which is not ${w.strong ? 'strong' : w.gentle ? 'gentle' : 'much of a wind'}`); continue }
      if (w.force) {
        if (w.force.kind === 'speed') row('wind', w, 'unchecked', `the wind here is a push of ${+size.toFixed(1)} m/s², not a speed`)
        else if (!close(size, w.force.value, .08, .1)) { row('wind', w, close(size, w.force.value, .2, .2) ? 'unchecked' : 'mismatch', `the wind pushes at ${+size.toFixed(2)} m/s², wanted ${+w.force.value.toFixed(2)}`); continue }
      }
      if (!w.way && /^(?:head|tail|cross)wind$/.test(w.word) && ctx.actor) {
        const aim = read.mentions.filter(m => bodies(m).length && !bodies(m).includes(ctx.actor)).map(m => boxOf(things(m)).center).at(-1), dir = aim && [aim[0] - ctx.actor.pos[0], aim[2] - ctx.actor.pos[2]], len = dir && Math.hypot(...dir)
        if (!len) { row('wind', w, 'unchecked', 'the direction of this wind was not checked'); continue }
        const along = (x * dir[0] + z * dir[1]) / len / size, side = Math.abs(x * dir[1] - z * dir[0]) / len / size, fit = w.word === 'crosswind' ? side : w.word === 'tailwind' ? along : -along
        row('wind', w, fit > .7 ? 'matches' : fit < .35 ? 'mismatch' : 'unchecked', fit > .7 ? `${+size.toFixed(1)} m/s² ${w.word === 'crosswind' ? 'across the way of the launch' : 'along it'}` : `it blows ${side > .7 ? 'across' : along > 0 ? 'with' : 'against'} the launch, which is not a clear ${w.word}`); continue
      }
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
  // Posts, brackets and tank walls that only hold up what was asked for need no words of their own.
  const helpers = new Set([...owner.keys()].map(o => o.id)), ties = [...ctx.sys.joints, ...ctx.sys.links]
  for (const w of ctx.sys.water) if (read.mentions.some(m => m.family === 'water')) for (const o of ctx.items) if (o.id.startsWith(w.id + '_wall')) helpers.add(o.id)
  for (let grew = true, n = 0; grew && n < 6; n++) {
    grew = false
    for (const o of ctx.items) if (!helpers.has(o.id) && !o.dynamic && o !== ctx.actor) {
      const x = worldAABB(o)
      if (ties.some(j => (j.a === o.id && helpers.has(j.b)) || (j.b === o.id && helpers.has(j.a))) || ctx.items.some(q => helpers.has(q.id) && !q.water && lowest(q) > .1 && Math.abs(worldAABB(q).min[1] - x.max[1]) < .08 && aabbGap(x, worldAABB(q)) < .08) || ctx.items.some(q => helpers.has(q.id) && !q.water && !q.dynamic && gapUnder(ctx, q) > .1 && aabbGap(x, worldAABB(q)) < .03 && x.max[1] > lowest(q))) { helpers.add(o.id); grew = true }
    }
  }
  const spare = [...ctx.things.values()].filter(x => !x.bodies.some(o => helpers.has(o.id)) && !x.bodies.includes(ctx.actor))
  const me = ctx.actor
  if (me && !owner.has(me) && gapUnder(ctx, me) > .15 && ![...ctx.sys.joints, ...ctx.sys.links].some(j => j.a === me.id || j.b === me.id)) row('placement', { text: me.name }, 'unchecked', `the launch object starts ${m2(gapUnder(ctx, me))} in the air`)
  const aloft = ctx.items.filter(o => !o.dynamic && !owner.has(o) && !(helpers.has(o.id) && ctx.sys.water.some(w => o.id.startsWith(w.id + '_wall'))) && (!standing().has(o) || (helpers.has(o.id) && o.size[1] > 2 * Math.max(o.size[0], o.size[2]) && gapUnder(ctx, o) > .3)))
  if (aloft.length && ctx.world.floor !== false) row('placement', { text: aloft[0].name }, 'unchecked', `a fixed part that hangs in the air, ${m2(gapUnder(ctx, aloft[0]))} above what is under it`)
  const extras = [...new Set(spare.map(x => x.bodies[0].name.replace(/ \d+$/, '')))]
  for (const u of read.unread) row('word', u, 'unchecked', `Afterimage does not measure "${u.text}"`)
  // A "no" needs words that were understood. Where a thing is, or that it is missing, depends on the whole clause,
  // so one odd word in the same list item or sentence turns that into "not checked". A size only depends on the words next to it.
  const odd = new Set(read.unread.flatMap(u => Array.from({ length: u.to - u.from }, (_, i) => u.from + i)))
  const stop = i => /^[.,;:()]$/.test(read.tokens[i]?.t ?? '.') || read.tokens[i].t === 'and'
  for (const r of rows) if (r.status === 'mismatch' && r.from != null && /^(?:placement|distance|size|behaviour|angle|object|count|wind)$/.test(r.kind)) {
    let a = r.from - 1, b = r.to
    const wide = /^(?:placement|distance)$/.test(r.kind) || /^nothing in the scene is|makes it move/.test(r.detail), ends = wide ? i => !read.tokens[i] || read.tokens[i].t === '.' || (read.tokens[i].t === ',' && /^(?:a|an|the|and|two|three|four|five|six)$/.test(read.tokens[i + 1]?.t ?? '')) : stop
    if (r.kind === 'count' && /\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|pair|both|one)\b/i.test(r.text)) { a++; b-- } else { while (a > 0 && !ends(a)) a--; while (b < read.tokens.length && !ends(b)) b++ }
    let near = false
    for (let i = a; i <= b; i++) near ||= odd.has(i)
    if (/^nothing in the scene is/.test(r.detail)) near ||= rows.some(q => q.kind === 'word' && q.status === 'unchecked' && q.from != null && q.from <= r.to + 1 && q.to >= r.from - 1)
    if (near) Object.assign(r, { status: 'unchecked', detail: `${r.detail}. Afterimage did not understand the words around it` })
  }
  return { rows, bound, extras, spare, goalWords }
}
