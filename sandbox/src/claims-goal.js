// Compares the assistant's goal checks with the user's goal sentence, as the app itself reads it.
import { compileScenario } from './scenario.js'
import { vocabulary, describe } from './language.js'
import { worldAABB } from './preflight.js'
import { groupAABB } from './placements.js'
import { NOUNS, COLOURS, isPlural, sameNoun, singularize, wordsOf } from './claims-read.js'
import { hueWord } from './claims-measure.js'
import { goalsMatch } from './coverage.js'

const ids = (...lists) => lists.flat(2).filter(Number.isInteger)
const touched = r => ids(r.target, r.via, r.after, r.subject, r.support, r.surface, r.boundTarget, r.targets, r.subjects, r.sequence, r.causedBy, r.boundTargets)
const covers = (big, small) => small.every(x => big.includes(x))

// Is the built rule set at least as strict as this one rule the user asked for?
function met(want, rules, ctx) {
  const of = (...kinds) => rules.filter(r => kinds.includes(r.kind))
  // "At least 3 of 4": how many of the wanted objects must succeed, whatever else is listed.
  const counted = (r, targets, count, mode) => {
    const have = r.targets ?? r.subjects ?? ids(r.target, r.subject), n = r.count ?? have.length, how = r.mode ?? 'at_least'
    if (mode === 'at_least') return how !== 'at_most' && n - have.filter(x => !targets.includes(x)).length >= count
    if (mode === 'at_most') return how !== 'at_least' && n <= count && covers(have, targets)
    return how === 'exact' && n === count && covers(have, targets) && covers(targets, have)
  }
  const samePart = (a, b) => a === b || (Number.isInteger(a) && Number.isInteger(b) && ctx.items[a].id.includes('.') && ctx.items[a].id.split('.')[0] === ctx.items[b].id.split('.')[0])
  const T = want.targets ?? want.subjects ?? ids(want.target, want.subject)
  switch (want.kind) {
    case 'hit': return of('hit').some(r => r.target === want.target && (want.via == null || r.via === want.via) && (want.after == null || r.after === want.after) && (want.deadline == null || r.deadline <= want.deadline))
      || (want.via == null && want.after == null && want.deadline == null && (of('hitAll').some(r => r.targets.includes(want.target)) || of('afterEvent').some(r => r.target === want.target) || of('hit').some(r => samePart(r.target, want.target)) || of('hitAny').some(r => r.targets.every(x => samePart(x, want.target)))))
    case 'hitAll': return covers([...ids(of('hit').map(r => r.target)), ...ids(of('hitAll').map(r => r.targets))], T)
    case 'hitAny': return of('hit').some(r => T.includes(r.target)) || of('hitAll').some(r => r.targets.some(t => T.includes(t))) || of('hitAny').some(r => covers(T, r.targets))
    case 'avoid': case 'avoidAll': return covers([...ids(of('avoid').map(r => r.target)), ...ids(of('avoidAll').map(r => r.targets))], T)
    case 'topple': case 'move': return of(want.kind).some(r => r.value >= want.value * .99 && counted(r, T, want.count ?? T.length, want.mode ?? 'at_least'))
    case 'chain': return of('chain').some(r => want.sequence ? r.sequence && r.noSkip !== false && want.sequence.join() === r.sequence.join() : r.via === want.via && covers(r.targets ?? [], want.targets)) || of('topple', 'move').some(r => r.causedBy?.includes(want.via) && covers(r.causedBy, want.targets ?? []))
    case 'offSupport': case 'onSurface': {
      if (want.kind === 'onSurface' && T.length === 1 && T[0] === ctx.actor && of('on').some(r => samePart(r.target, want.surface) && (!want.stop || r.stop))) return true
      const where = want.kind === 'offSupport' ? 'support' : 'surface'; return of(want.kind).some(r => samePart(r[where], want[where]) && (!want.stop || r.stop) && counted(r, T, want.count ?? T.length, want.mode ?? 'at_least')) }
    case 'near': return of('near').some(r => samePart(r.target, want.target) && r.value > 0 && r.value <= want.value * 1.01)
    case 'on': return of('on').some(r => samePart(r.target, want.target) && (!want.stop || r.stop)) || of('onSurface').some(r => samePart(r.surface, want.target) && counted(r, [ctx.actor], 1, 'at_least') && (!want.stop || r.stop))
    case 'inside': return of('inside').some(r => (!want.stop || r.stop) && ['x', 'y', 'z'].every(k => r.bounds?.[k + 'Min'] >= want.bounds[k + 'Min'] - .12 && r.bounds?.[k + 'Max'] <= want.bounds[k + 'Max'] + .12))
    case 'through': return of('through').some(r => covers(r.apertures, want.apertures)) && (want.boundKind !== 'hit' || of('through').some(r => r.boundTarget == null || r.boundTarget === want.boundTarget))
    case 'avoidAperture': return of('avoidAperture').some(r => covers(r.apertures, want.apertures) && (r.scope === want.scope || r.scope === 'always'))
    case 'travel': case 'rise': return of(want.kind).some(r => r.value >= want.value * .99)
    case 'crossGap': return of('crossGap').some(r => r.axis === want.axis && r.gapMin <= want.gapMin + .15 && r.gapMax >= want.gapMax - .15 && r.groundY >= (want.groundY ?? 0) - .05)
    case 'broken': return of('broken').some(r => covers(want.links, r.links) && (r.count ?? 1) >= (want.count ?? 1) && inTime(want, r))
    case 'triggered': return of('triggered').some(r => r.trigger === want.trigger && inTime(want, r))
    case 'floats': case 'sinks': return of(want.kind).some(r => r.subject === want.subject)
    case 'stays': return of('stays').some(r => covers(r.subjects, want.subjects) && r.seconds >= want.seconds * .99 && r.lean <= 45)
    case 'afterEvent': return of('afterEvent').some(r => r.subject === want.subject && r.target === want.target && r.event === want.event && r.threshold >= want.threshold * .99)
  }
  return null // a rule this version does not know how to compare
}

const inTime = (want, r) => want.deadline == null || r.deadline <= want.deadline + 1e-6

const say = (rule, items) => { try { return describe(rule, items) } catch { return rule.kind } }

// Checks that cannot be right whatever the goal says.
function impossible(rules, ctx) {
  const out = [], openings = ctx.world.context?.extensions?.apertures ?? []
  for (const r of rules) {
    if (r.kind === 'inside' && r.bounds) {
      const b = r.bounds, size = ['x', 'y', 'z'].map(k => b[k + 'Max'] - b[k + 'Min']), word = wordsOf(r.name)
      const named = ctx.items.filter(o => wordsOf(o.name + ' ' + o.id).some(w => word.some(x => sameNoun(w, x)))), bb = named.length ? groupAABB(named) : null
      if (size.some(v => !(v > 0) || v > 40) || (bb && ['x', 'y', 'z'].some((k, i) => b[k + 'Max'] > bb.max[i] + (k === 'y' ? 1 : .3) || b[k + 'Min'] < bb.min[i] - .3))) out.push(`the zone "${r.name}" (${size.map(v => +v.toFixed(1)).join(' by ')} m) is larger than the ${r.name} in the scene`)
    }
    if (r.kind === 'near' && !(r.value > 0)) out.push('the distance for "near" is not a positive number')
    if (r.kind === 'crossGap') {
      const i = r.axis ?? 0, ends = ctx.items.filter(o => !o.dynamic).map(worldAABB)
      if (!ends.some(b => Math.abs(b.max[i] - r.gapMin) < .2) || !ends.some(b => Math.abs(b.min[i] - r.gapMax) < .2)) out.push(`there is no gap from ${r.gapMin} to ${r.gapMax} m`)
    }
    for (const id of r.kind === 'through' ? r.apertures ?? [] : []) {
      const a = openings.find(x => x.id === id), deps = ctx.items.filter(o => (a?.deps?.required ?? a?.wallIds ?? []).includes(o.id))
      if (!a || !deps.length) continue
      const bb = groupAABB(deps)
      if (['x', 'y', 'z'].some((k, i) => i !== a.axis && !(k === 'y' && a.yMin <= .05 && a.yMax <= bb.max[1] + .5) && (a[k + 'Max'] > bb.max[i] + .5 || a[k + 'Min'] < bb.min[i] - .5))) out.push(`the opening "${a.name}" is larger than the parts around it`)
    }
  }
  return out
}

/**
 * status: 'matches' (the check is the same or stricter), 'mismatch', or 'unchecked' (the app could not read the goal).
 */
// Sentences that describe or ask to set up the scene, and words that make a sentence part of the goal.
const SETTING = /^(?:please |now )?(?:(?:can|could) you )?(?:set up|build|make me|put|place|use|imagine|picture|there(?:'s| is| are)|i(?:'ve| have)|we(?:'ve| have))\b|^[a-z ]{3,30}:\s|^(?:a|an|the|very|two|three|four|five|\d+)\b/i
const DEMAND = /\b(?:must|should|needs? to|has to|have to|without|never|don['’]?t|do not|avoid|only|so that|hits?|knocks?|topples?|lands?|finish(?:es)?|stops?|reach(?:es)?|stays?|throw|push|roll|shoot|kick)\b/i
export function compareGoal({ goalText, builtGoal, compiled, world, actor, bound = [], read = null, prompt = '' }) {
  const lines = (compiled?.rules ?? []).map(r => say(r, world.items)), items = world.items
  const base = { lines, problems: [], userRules: [], status: 'none', detail: '' }
  if (!goalText) return base
  const problems = base.problems
  // An answer may quote a scene sentence along with the goal. That changes nothing.
  const flat = t => String(t ?? '').toLowerCase().replace(/[^a-z0-9.]+/g, ' ').replace(/\.(?!\d)/g, ' ').replace(/\s+/g, ' ').trim()
  const quoted = flat(builtGoal).length >= flat(goalText).length && flat(prompt).includes(flat(builtGoal)) && flat(builtGoal).includes(flat(goalText))
  // It may also leave out sentences before the goal that only set the scene.
  const asked = goalText.split(/(?<=[a-z0-9)])[.!?;]\s+/i), from = asked.findIndex((_, i) => i && flat(asked.slice(i).join('. ')) === flat(builtGoal))
  const partly = from > 0 && asked.slice(0, from).every(s => SETTING.test(s) && !DEMAND.test(s))
  if (builtGoal && !quoted && !partly && !goalsMatch(goalText, builtGoal)) problems.push(`Goal changed: you asked "${goalText}", built scene used "${builtGoal}".`)
  if (!compiled?.rules?.length) return { ...base, status: problems.length ? 'mismatch' : 'unchecked', detail: 'The app could not turn this goal into a check.' }
  const ctx = { world, items, actor: compiled.actor ?? actor }, rules = compiled.rules
  problems.push(...impossible(rules, ctx).map(x => `Goal contradiction: ${x}.`))

  // Read the goal without the assistant's checks. Names may come from the user's own words.
  const ext = world.context?.extensions ?? {}, clean = { ...world, context: { ...world.context, extensions: { ...ext, builder: { ...ext.builder, goalChecks: undefined, goal: undefined } } } }
  const strict = vocabulary(world), nouns = (read?.mentions ?? []).map(m => ({ m, idx: (bound[m.index] ?? []).flatMap(x => x.bodies).map(o => items.indexOf(o)).filter(i => i >= 0) }))
  const main = x => x.idx.reduce((a, b) => items[a].size[0] * items[a].size[2] >= items[b].size[0] * items[b].size[2] ? a : b)
  // First this file's own reading, clause by clause. It counts as read only when every word was understood.
  const own = readGoal(goalText, { nouns, items, world, actor: ctx.actor })
  if (own.wants.length || own.avoid.length) {
    const lost = [], seen = new Set()
    for (const w of own.wants) {
      const ok = holds(w, rules, ctx)
      if (ok === false) problems.push(`Goal contradiction: your goal means "${w.say ?? say(w, items)}", but the check is "${lines.join(' and ')}".`)
      else if (ok === null) lost.push(w.say ?? say(w, items))
    }
    const safe = new Set(ids(rules.filter(r => /^avoid/.test(r.kind)).flatMap(r => [r.target, r.targets]))), left = own.avoid.filter(i => i !== ctx.actor && !safe.has(i) && !seen.has(i) && seen.add(i))
    if (left.length) problems.push(`Goal contradiction: the sentence says not to touch ${left.slice(0, 3).map(i => items[i].name).join(', ')}, but no avoid check covers ${left.length === 1 ? 'it' : 'them'}.`)
    const hit = rules.filter(r => ['hit', 'hitAll'].includes(r.kind)).flatMap(touched).filter(i => own.avoid.includes(i))
    if (hit.length) problems.push(`Goal contradiction: the sentence says not to touch ${items[hit[0]].name}, but the check asks for it.`)
    if (problems.length) return { ...base, status: 'mismatch', detail: problems[0] }
    if (own.full && !lost.length) return { ...base, userRules: own.wants.map(w => w.say ?? say(w, items)), status: 'matches', detail: lines.join(' · ') }
    if (own.full) return { ...base, status: 'unchecked', detail: `The app cannot compare "${lost[0]}" with the check. It will test: ${lines.join(' · ')}` }
  }

  const lookup = text => {
    // "the table" is its top, the part things stand on.
    const whole = nouns.filter(x => x.idx.length > 1 && x.m.count.n === 1 && NOUNS.get(x.m.noun)?.many && wordsOf(text).join() === (/^the /i.test(text) ? 'the,' : '') + x.m.noun)
    if (whole.length === 1) return main(whole[0])
    const w = wordsOf(text), hit = nouns.filter(x => x.idx.length === 1 && w.includes(x.m.noun) && (nouns.filter(y => y.m.noun === x.m.noun).length === 1))
    if (hit.length === 1 && w.filter(x => x !== 'the' && x !== 'a').length === 1) return hit[0].idx[0]
    return strict(text)
  }
  // The parser knows a fixed list of plurals. Other nouns of the sentence are passed to it as "objects".
  const tries = [{ text: goalText }], group = nouns.filter(x => x.idx.length > 1)
  const all = t => t.replace(/^(\s*(?:knock (?:over|down)|topple|tip over|move|push)\s+)(?:the\s+)?(?=[a-z]+s\b)/i, '$1all the ')
  tries.push({ text: all(goalText) })
  const cut = goalText.search(/[\s,]+(?:and\s+|but\s+)?(?:without\s|don['’]t\s|do not\s|never\s|avoid(?:ing)?\s)/i), head = cut > 0 ? goalText.slice(0, cut) : '', tail = cut > 0 ? goalText.slice(cut) : ''
  const kept = head && !/\b(?:through|move|push|topple|over|enter|before|then|within)\b/i.test(tail) ? nouns.filter(x => x.idx.length && wordsOf(tail).includes(x.m.noun)) : []
  const avoid = kept.length && /touch|hit|avoid|contact|strik|bump/i.test(tail) ? [{ kind: 'avoidAll', targets: kept.flatMap(x => x.idx).filter(i => i !== ctx.actor), type: kept[0].m.said }] : null
  if (avoid) tries.push({ text: head, avoid }, { text: all(head), avoid })
  for (const x of group) for (const { text, avoid: also } of tries.slice(0, 4)) {
    const swap = all(text).split(/\b/).map(w => w.length > 2 && singularize(w) === x.m.noun && w.toLowerCase() !== x.m.noun ? 'objects' : w).join('')
    if (swap !== all(text)) tries.push({ text: swap, avoid: also, only: x.idx })
  }
  let parsed = null, reason = '', used = null
  for (const t of tries.slice(0, 12)) {
    try { parsed = compileScenario(t.text, { engine: 'rapier', world: clean, actor: ctx.actor, lookup }).goal; used = t; break } catch (err) { reason ||= String(err?.message ?? err).slice(0, 200) }
  }
  if (parsed) {
    if (used.avoid) parsed.rules.push(...used.avoid)
    base.userRules = parsed.rules.map(r => say(r, items))
    if (parsed.actor !== ctx.actor && !rules.some(r => r.causedBy?.includes(parsed.actor) || r.via === parsed.actor)) problems.push(`Goal contradiction: your goal launches "${items[parsed.actor].name}", but the scene launches "${items[ctx.actor].name}".`)
    let unknown = null
    for (const want of parsed.rules) {
      // "All the crates" means the crates of the sentence, not every box in the scene.
      if (!used.only && met(want, rules, ctx)) continue
      const set = used.only ?? group.filter(x => want.type && wordsOf(want.type).includes(x.m.noun)).map(x => x.idx)[0], key = want.targets ? 'targets' : 'subjects'
      if (set && want[key] && want.count != null) {
        const left = set.filter(i => want[key].includes(i))
        if (left.length > 1) { if (want.count === want[key].length) want.count = left.length; want[key] = left; if (used.only) want.type = 'parts' }
      }
      const ok = met(want, rules, ctx)
      if (ok === null) unknown = want
      else if (!ok) problems.push(`Goal contradiction: your goal means "${say(want, items)}", but the check is "${lines.join(' and ')}".`)
    }
    if (problems.length) return { ...base, status: 'mismatch', detail: problems[0] }
    return unknown ? { ...base, status: 'unchecked', detail: `The app cannot compare "${say(unknown, items)}" with the check.` } : { ...base, status: 'matches', detail: lines.join(' · ') }
  }
  // Read what can be read: each part of "rise 3 m, then hit the target" on its own.
  const parts = goalText.split(/\s*,\s*(?:(?:and|then)\s+)*|\s+(?:and then|then|and)\s+/i).filter(x => x.trim().length > 3).slice(0, 6)
  if (parts.length > 1) for (const text of parts) {
    let some = null
    try { some = compileScenario(text, { engine: 'rapier', world: clean, actor: ctx.actor, lookup }).goal } catch { continue }
    for (const want of some.rules) if (met(want, rules, ctx) === false) problems.push(`Goal contradiction: part of your goal means "${say(want, items)}", but the check is "${lines.join(' and ')}".`)
  }
  // A guess from single words is only a "no" when the goal opens with a verb this app knows.
  const guess = contradictions(goalText, rules, { ...ctx, nouns }), clear = !/^\w+ none\b/i.test(goalText) && (own.wants.length || own.avoid.length || (/^(?:please |now |then )?(?:hit|strike|knock|topple|tip|touch|push|move|throw|make|use|land|go|get the|score|bounce|jump|fly|avoid|finish|stop within|stop on|stop in|roll|don['’]t|do not|never)\b/i.test(goalText) && !/\b(?:none|before|until|unless|instead)\b/i.test(goalText)))
  if (clear) problems.push(...guess)
  return { ...base, reason, status: problems.length ? 'mismatch' : 'unchecked', detail: problems[0] ?? `The app did not confirm that this check matches your goal. It will test: ${lines.join(' · ')}` }
}

// For goals the parser cannot read: find checks that clearly test something else.
function contradictions(goalText, rules, ctx) {
  const out = [], low = goalText.toLowerCase().replace(/’/g, "'").slice(0, 400), items = ctx.items
  const act = rules.filter(r => !/^avoid/.test(r.kind)), has = (...k) => act.some(r => k.includes(r.kind)), kinds = [...new Set(act.map(r => r.kind))].join(', ')
  // Which built parts do the goal's nouns mean?
  const cut = low.search(/\b(?:without|avoid(?:ing)?|never|do not|don't|not to)\b/), wanted = cut < 0 ? low : low.slice(0, cut), banned = cut < 0 ? '' : low.slice(cut)
  const partsFor = text => {
    const words = wordsOf(text)
    const named = ctx.nouns.filter(x => x.idx.length && words.includes(x.m.noun))
    const own = new Set(named.flatMap(x => x.idx))
    if (named.length) return { set: own, names: named.map(x => x.m.noun) }
    const list = items.flatMap((o, i) => wordsOf(o.name).some(w => words.includes(w) && w.length > 2) ? [i] : [])
    return { set: new Set(list), names: list.map(i => items[i].name) }
  }
  const good = partsFor(wanted), bad = partsFor(banned)
  if (banned && bad.set.size) {
    const need = [...bad.set].filter(i => i !== ctx.actor), safe = new Set(ids(rules.filter(r => /^avoid/.test(r.kind)).flatMap(r => [r.target, r.targets])))
    const verb = /\b(?:move|push|topple|knock over|disturb|displace)\b/.test(banned)
    const wrong = act.filter(r => ['hit', 'hitAll', 'hitAny', ...(verb ? ['move', 'topple', 'offSupport'] : [])].includes(r.kind) && touched(r).some(i => need.includes(i)) && !(r.mode === 'at_most' && r.count === 0))
    if (wrong.length) out.push(`Goal contradiction: the sentence says not to touch "${bad.names[0]}", but the check asks for it.`)
    else if (!verb && need.length && !need.every(i => safe.has(i)) && !rules.some(r => r.kind === 'avoidAperture')) out.push(`Goal contradiction: the sentence says not to touch "${bad.names[0]}", but no avoid check covers ${need.filter(i => !safe.has(i)).slice(0, 3).map(i => items[i].name).join(', ')}.`)
  }
  if (!act.length) return out
  const verbs = [
    [/\b(?:knock|tip)(?:s|ed|ing)?\b[^.]*?\b(?:over|down)\b|\btopple/, 'fall over', ['topple', 'offSupport', 'move']],
    [/\b(?:knock|push|get|slide|drop)(?:s|ed|ing)?\b[^.]*?\boff\b/, 'come off its support', ['offSupport', 'onSurface']],
    [/^(?:hit|strike)\b/, 'be hit', ['hit', 'hitAny', 'hitAll', 'afterEvent', 'triggered']],
    [/^(?:land|finish|stop|end|come to rest)\b.*\bon\b/, 'end up on something', ['on', 'onSurface', 'near', 'inside']],
    [/^(?:stop|finish|end|come to rest|stay)\b/, 'stop or finish somewhere', ['near', 'on', 'onSurface', 'inside', 'avoid', 'floats', 'sinks', 'stays', ...(/\baway\b/.test(wanted) ? ['travel'] : [])]],
    [/\b(?:jump|fly|leap|go|get|pass)\b.*\bover\b/, 'go over something', ['rise', 'crossGap', 'through', 'hit', 'near', 'on', 'onSurface', 'inside']],
    [/\binto\b/, 'end up inside or against something', ['inside', 'through', 'hit', 'hitAny', 'hitAll', 'near', 'on', 'onSurface', 'floats', 'sinks', 'triggered', 'afterEvent', ...(/^(?:push|shove|knock|nudge|drive|shift|move)\b/.test(wanted) ? ['move', 'topple', 'offSupport'] : [])]],
    [/\bthrough\b/, 'go through something', ['through']],
  ].find(([re]) => re.test(wanted))
  if (verbs && !has(...verbs[2])) return [...out, `Goal contradiction: something must ${verbs[1]}, but the check only tests "${kinds}".`]
  if (/\b(?:knock|tip)\b[^.]*\bover\b(?!\s+(?:the|a)\s+(?:line|edge|wall|fence))|\btopple/.test(wanted) && !has('topple') && !(has('offSupport') && /\b(?:stack|tower|pile)\b/.test(wanted))) return [...out, `Goal contradiction: something must fall over, but the check only tests "${kinds}".`]
  for (const r of act) if (r.kind === 'topple' && r.value < 45) out.push(`Goal contradiction: tilting ${r.value}° is not falling over.`)
  // How many
  const all = /\b(?:all|every|each|both)\b/.test(wanted), group = act.filter(r => (r.targets ?? r.subjects)?.length || r.count != null)
  for (const r of group) if (all && r.kind !== 'hitAny' && r.kind !== 'chain' && ((r.mode ?? 'at_least') === 'at_most' || (r.count ?? (r.targets ?? r.subjects)?.length ?? 1) < Math.max(2, [...good.set].filter(i => items[i].dynamic || r.kind === 'hitAll').filter(i => i !== ctx.actor).length))) out.push(`Goal contradiction: the sentence says "all", but the check is "${say(r, items)}".`)
  if (all && has('hitAny')) out.push('Goal contradiction: the sentence says "all", but one hit is enough for the check.')
  const count = /\b(exactly|at least|at most)?\s*(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?!m\b|cm\b|met|cent|s\b|sec|deg|kg\b)(?:of\s+the\s+)?[a-z]+/.exec(wanted)
  if (count && group.length) {
    const n = /^\d/.test(count[2]) ? +count[2] : ['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'].indexOf(count[2]), mode = { exactly: 'exact', 'at most': 'at_most' }[count[1]] ?? 'at_least'
    if (!group.some(r => (mode === 'at_least' ? (r.mode ?? 'at_least') !== 'at_most' && (r.count ?? (r.targets ?? r.subjects)?.length ?? 1) >= n : r.mode === mode && r.count === n))) out.push(`Goal contradiction: sentence asks for "${count[1] ?? 'at least'} ${n}", but goal_checks checks "${group.map(r => `${r.mode ?? 'at_least'} ${r.count ?? (r.targets ?? r.subjects)?.length ?? 1}`).join(', ')}".`)
  }
  const limit = /\b(?:within|in under|in less than|by)\s+(\d*\.?\d+)\s*s(?:ec|econds?)?\b/.exec(wanted)
  if (limit && !rules.some(r => r.deadline <= +limit[1])) out.push(`Goal contradiction: the sentence sets a limit of ${limit[1]} s, but the check does not.`)
  if (/\bthen\b/.test(wanted) && act.filter(r => r.kind === 'hit').length > 1 && !act.some(r => r.after != null)) out.push('Goal contradiction: the sentence gives an order, but the check does not.')
  // The check must look at what the goal names.
  const free = /\b(?:escape|leave|get out|get away|exit|clear|below|fall)\b/.test(wanted) || /^launch\b/.test(wanted), named = [...good.set].filter(i => i !== ctx.actor), looks = new Set(act.flatMap(touched).concat(rules.flatMap(touched)))
  const area = act.some(r => ['inside', 'through', 'crossGap'].includes(r.kind)) || (has('rise') && /\bover\b/.test(wanted))
  // Only for a verb that acts on what it names. "Get past the barrier" may be checked by a distance.
  const acts = /^(?:hit|strike|touch|knock|topple|tip|push|move|shove|reach|bump|smash|break|snap|press|land|finish|stop)\b/.test(wanted.trim())
  if (!out.length && acts && named.length && !free && !area && !named.some(i => looks.has(i) || [...looks].some(j => items[j].id.includes('.') && items[j].id.split('.')[0] === items[i].id.split('.')[0]))) out.push(`Goal contradiction: your goal names ${[...new Set(named.map(i => items[i].name))].slice(0, 3).join(', ')}, but no check looks at it.`)
  return out
}


// ---- reading the goal without the assistant ----
const COUNT = { a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12, both: 2, single: 1 }
const numberOf = w => (/^\d*\.?\d+$/.test(w ?? '') ? +w : COUNT[w])
const METRES = { m: 1, metre: 1, meter: 1, cm: .01, centimetre: .01, centimeter: .01, mm: .001, ft: .3048, foot: .3048, feet: .3048, inch: .0254, inche: .0254 }
const LEN = String.raw`(\d*\.?\d+|half an?|one|two|three|four|five|a) ?(m|met(?:er|re)s?|cm|centimet(?:er|re)s?|mm|ft|foot|feet|inch(?:es)?)`
const metres = (n, u) => (/^half/.test(n) ? .5 : numberOf(n)) * (METRES[u] ?? METRES[u.replace(/s$/, '')] ?? .0254)
const FILLER = /^(?:please|now|then|just|so|only|finally|also|try to|can you|could you|your goal is to|the goal is to|i want (?:you )?to|i would like (?:you )?to|and|but|first|see if you can)\s+/

// Words such as "the last domino", "both crates", "the yellow one" as parts of the scene, or null.
function refer(text, ctx, memory) {
  const { nouns, items, actor } = ctx, w = text.trim().split(/\s+/).filter(Boolean)
  const out = { idx: [], mode: 'at_least', n: null, all: false, any: false, none: false, plural: false }
  let i = 0
  const take = re => (re.test(w.slice(i).join(' ') + ' ') ? (i += re.exec(w.slice(i).join(' ') + ' ')[0].trim().split(/\s+/).length, true) : false)
  if (take(/^(?:exactly|only|just|precisely) /)) out.mode = 'exact'
  else if (take(/^(?:at least|no fewer than|no less than|a minimum of) /)) out.mode = 'at_least'
  else if (take(/^(?:more than|over) /)) out.more = 1
  else if (take(/^(?:at most|no more than|up to|a maximum of) /)) out.mode = 'at_most'
  else if (take(/^(?:fewer than|less than) /)) { out.mode = 'at_most'; out.more = -1 }
  { const more = /^(\w+) or more (?:of )?/.exec(w.slice(i).join(' ') + ' '); if (more && numberOf(more[1]) !== undefined) { out.n = numberOf(more[1]); i += more[0].trim().split(' ').length; out.fixed = true } }
  if (take(/^(?:all|every|each)(?: single)?(?: one)?(?: of)? /)) out.all = true
  else if (take(/^both(?: of)? /)) { out.all = true; out.n = 2 }
  else if (take(/^any(?: one)?(?: of)? /)) out.any = true
  else if (take(/^(?:none|any)(?: of)? /)) out.none = true
  else if (take(/^half(?: of)? /)) out.half = true
  else if (take(/^most(?: of)? /)) return null
  if (out.all && numberOf(w[i]) > 1) out.n ??= numberOf(w[i++])
  else if (!out.fixed && numberOf(w[i]) !== undefined && !(/^an?$/.test(w[i]))) { out.n = numberOf(w[i++]) + (out.more ?? 0); take(/^of /); if (out.mode === 'at_least' && out.more === undefined && !/^(?:at least|no)/.test(text)) out.bare = true }
  const n0 = out.n
  while (/^(?:the|a|an|of|those|these|its|other|same|remaining|first|last|second|third|top|bottom|middle|nearest|nearer|closest|closer|farthest|farther|furthest)$/.test(w[i] ?? '') || COLOURS.has(w[i])) {
    if (COLOURS.has(w[i])) out.colour = w[i] === 'grey' ? 'gray' : w[i]
    else if (/^(?:other|remaining)$/.test(w[i])) out.other = true
    else if (/^(?:first|last|second|third|top|bottom|middle|nearest|nearer|closest|closer|farthest|farther|furthest)$/.test(w[i])) out.order = w[i]
    i++
  }
  const rest = w.slice(i), say = rest.at(-1) ?? '', noun = singularize(say)
  if (/^(?:it|them)$/.test(say) || (!rest.length && (out.other || out.order || out.all || n0 != null || out.colour)) || /^ones?$/.test(say)) {
    if (!memory.idx?.length) return null
    const base = /^(?:it|them)$/.test(say) ? memory.idx : memory.pool ?? memory.idx
    out.idx = [...base]; out.noun = memory.noun; out.said = memory.said
  } else {
    if (!noun || rest.length > 3) return null
    const same = nouns.filter(x => x.m.noun === noun), near = same.length ? same : nouns.filter(x => sameNoun(x.m.noun, noun) || (x.m.arrange && sameNoun(x.m.arrange.kind === 'stack' ? 'tower' : x.m.arrange.kind, noun)) || (x.m.arrange?.kind === 'stack' && /^(?:tower|stack|pile)$/.test(noun)) || x.m.words?.includes(noun))
    let own = near.filter(x => x.idx.length)
    out.kin = [...new Set(own.flatMap(x => x.idx))]
    const extra = rest.slice(0, -1).filter(v => !['cardboard'].includes(v))
    if (extra.length) { const f = own.filter(x => x.m.words?.some(q => extra.includes(q)) || x.idx.every(k => extra.every(e => wordsOf(items[k].name).includes(e))) || x.m.facts.some(q => extra.includes(q.word))); if (f.length) own = f; else return null }
    if (out.colour) { const f = own.filter(x => x.m.facts.some(q => q.kind === 'colour' && (q.word === 'grey' ? 'gray' : q.word) === out.colour)); if (f.length) own = f }
    out.idx = [...new Set(own.flatMap(x => x.idx))]
    if (!out.idx.length) out.idx = items.flatMap((o, k) => wordsOf(o.name).includes(noun) ? [k] : [])
    if (own.length === 1 && own[0].idx.length > 1 && own[0].m.count.n === 1 && NOUNS.get(own[0].m.noun)?.many) out.one = own[0].idx
    out.noun = noun; out.said = say; out.plural = isPlural(say)
    if (!out.idx.length) return null
  }
  if (out.colour && out.idx.length > 1) out.idx = out.idx.filter(k => hueWord(items[k].color).includes(out.colour))
  if (out.other) { out.idx = out.idx.filter(k => !memory.idx?.includes(k) || memory.count === 1); if (memory.count === 1) out.all = true }
  const pool = out.kin ?? [...out.idx]
  if (out.order && out.idx.length > 1) {
    const from = items[actor]?.pos ?? [0, 0, 0], far = k => Math.hypot(items[k].pos[0] - from[0], items[k].pos[2] - from[2]), high = k => items[k].pos[1] + items[k].size[1] / 2
    const spread = a => Math.max(...out.idx.map(k => items[k].pos[a])) - Math.min(...out.idx.map(k => items[k].pos[a])), side = spread(0) >= spread(2) ? 0 : 2
    // Side by side as seen from the launch: only the middle one is clear.
    if (!/top|bottom/.test(out.order) && side === 2 && spread(2) > 2 * spread(0) && out.order !== 'middle') return null
    if (out.order === 'middle' && out.idx.length % 2 === 0) return null
    const s = [...out.idx].sort(out.order === 'middle' ? (a, b) => items[a].pos[side] - items[b].pos[side] :/top|bottom/.test(out.order) ? (a, b) => high(a) - high(b) : (a, b) => far(a) - far(b)), at = { first: 0, second: 1, third: 2, bottom: 0, nearest: 0, nearer: 0, closer: 0, closest: 0, middle: (s.length - 1) / 2 }[out.order] ?? s.length - 1
    if (s[at] === undefined) return null
    out.idx = [s[at]]
  }
  if (!out.idx.length) return null
  if (out.half) { out.n = Math.ceil(out.idx.length / 2) }
  if (out.n != null && out.n > out.idx.length) return null
  if (out.mode === 'exact' && out.n == null) { if (out.idx.length !== 1) return null; out.mode = 'at_least' }
  // "Hit the crate" with two crates is not clear.
  if (!out.plural && out.idx.length > 1 && !out.one && out.n == null && !out.all && !out.any && !out.none && !/^them$/.test(say) && !/^(?:tower|stack|pile|row|line|pyramid|ring)$/.test(out.noun)) { if (/^an? /.test(text + ' ')) { out.any = true } else return null }
  Object.assign(memory, { idx: out.idx, pool, noun: out.noun, said: out.said, count: out.n })
  return out
}

const VERBS = [
  ['avoid', /^(?:without (?:ever )?(?:touching|hitting|bumping(?: into)?|knocking|contacting|striking|disturbing)|(?:while |and )?avoid(?:ing)?|(?:do not|don't|never) (?:touch|hit|bump|strike|let it touch)|not (?:touching|hitting|touch|hit)?|touch(?:ing)? none of|hit none of|(?:miss|missing)|leave(?= .* (?:alone|untouched)$)|stay(?:ing)? (?:clear|away) (?:of|from)|clear of) ?(.*?)(?: alone| untouched)?$/],
  ['move', new RegExp(String.raw`^(?:move|push|shove|shift|slide|drive|nudge|displace|budge) (.+?) (?:by )?(?:(at least|more than|over|exactly|at most) )?${LEN}(?: or more| or further)?$`)],
  ['stays', /^(?:leave|leaving|keep|keeping) (.+?) (?:standing|up|upright|in place)(?: (?:for|at least|for at least) (.+))?$/],
  ['still', /^(?:leave|leaving|keep) (.+?) (?:where it is|where they are|still|in its place|unmoved)$/],
  ['still', /^(?:without moving|do not move|don't move) (.+)$/],
  ['offSupport', /^(?:knock|push|shove|slide|get|bump|throw|send) (.+?) off (?:of )?(.+)$/],
  ['off', /^(?:knock|push|shove|slide|bump|tip) (.+?) off$/],
  ['topple', /^(?:knock|tip|bowl|push) (?:over|down) (.+)$/], ['topple', /^(?:knock|tip|bowl|push) (.+?) (?:over|down)$/], ['topple', /^(?:topple|fell) (.+?)(?: over)?$/],
  ['press', /^(?:press|push|trigger|activate|step on|set off) (.+)$/],
  ['broken', /^(?:snap|break|cut|tear|sever) (.+)$/],
  ['via', /^(?:bounce|rebound|ricochet|bank) (?:it |the ball )?off (?:of )?(.+?) (?:into|onto|and (?:hit|into)|to hit|against) (.+)$/],
  ['hit', /^(?:hit|strike|touch|tap|reach|bump(?: into)?|clip|ring|contact|bounce off|smash into|crash into|run into|collide with|get to|make it to) (.+)$/],
  ['near', new RegExp(String.raw`^(?:finish|stop|end|end up|land|come to rest|get|settle)(?: up)? (?:within|less than|no more than|closer than) ${LEN} (?:of|from|away from|to) (.+)$`)],
  ['sinks', /^(?:sink|(?:finish|end|end up|land|stop|settle|come to rest) (?:at|on) the bottom of (?:the )?(?:water|pool|tank|pond|lake)|(?:finish|end up|end) (?:under ?water|under the water))$/],
  ['floats', /^(?:float|finish floating|end up floating|stay afloat)(?: (?:in|on) (?:the )?(?:water|pool|tank|pond|lake))?$/],
  ['inside', /^(?:finish|stop|end|end up|land|come to rest|get|drop|settle|go|fall) (?:in|inside|into) (.+)$/],
  ['on', /^(?:finish|stop|end|end up|land|come to rest|get|settle|rest|stay) (?:on|on top of|onto) (.+)$/],
  ['through', /^(?:go|going|pass|passing|fly|flying|roll|rolling|travel|get|fit|shoot) through (.+)$/],
  ['move', new RegExp(String.raw`^(?:move|push|shove|shift|slide|drive|nudge|displace|budge) (.+?)(?: (?:by )?(?:(at least|more than|over|exactly|at most) )?${LEN}(?: or more| or further)?)?$`)],
]
const NEW_VERB = /^(?:hit|strike|touch|tap|reach|bump|clip|ring|press|push|move|shove|shift|slide|knock|tip|topple|bowl|snap|break|cut|finish|stop|end|land|come|get|go|going|passing|flying|rolling|pass|fly|roll|float|sink|get|put|avoid|without|never|do|don't|not|leave|keep|stay|bounce|drop|miss|touching|avoiding|leaving|keeping)\b/

function readGoal(goalText, { nouns, items, world, actor }) {
  const out = { wants: [], avoid: [], full: true }, memory = {}, lost = () => { out.full = false }
  const ctx = { nouns, items, actor }, sys = world.systems ?? {}
  let text = String(goalText).toLowerCase().replace(/\s+(?:only|again|please)(?=[.!?]?$)/, '').replace(/^i (?:want|need|would like) (.+?) to\b/, 'make $1').replace(/^the goal is to /, '').replace(/’/g, "'").replace(/[!?]/g, '.').replace(/\.(?!\d)/g, ' . ').replace(/;/g, ' . ').replace(/(\d)([a-z])/g, '$1 $2').replace(/\s+/g, ' ').trim()
  // Break into clauses at a comma, "and", "then", "but", "while" or a negative.
  const parts = text.split(/\s*(?:\.|,)\s*|\s+(?=(?:without|while|but|and|then|avoiding|by going|before)\s)/).map(x => x.trim()).filter(Boolean)
  const clauses = []
  for (let c of parts.slice(0, 12)) {
    const then = /^(?:and )?then\b/.test(c) || /^and then\b/.test(c), before = /^before\b/.test(c)
    c = c.replace(/^(?:and then|then|and|but|while|before)\b\s*/, '').replace(/^by (?=going)/, '')
    let was; do { was = c; c = c.replace(FILLER, '') } while (c !== was)
    if (!c) { if (then) clauses.pending = true; continue }
    // "hit the crate and the cone": the second half borrows the verb.
    if (!NEW_VERB.test(c) && !/^(?:the |a )?(?:ball|it|use|make|send|throw|roll|launch|shoot|fire|let|with)\b/.test(c) && clauses.length) clauses.push({ text: c, borrow: true, then })
    else clauses.push({ text: c, then: then || clauses.pending, before })
    clauses.pending = false
  }
  let lastKind = null, lastVerb = '', lastHit = null
  for (const clause of clauses) {
    let c = clause.text, deadline = null, by = null, first = false, chained = false
    const time = /\s*\b(?:within|in under|in less than|in at most|before) (\d*\.?\d+|one|two|three|four|five|six|seven|eight|nine|ten|half a) ?(?:s|secs?|seconds?)\b/.exec(c)
    if (time) { deadline = /^half/.test(time[1]) ? .5 : numberOf(time[1]); c = (c.slice(0, time.index) + c.slice(time.index + time[0].length)).trim() }
    const chain = /\s*\b(?:by|with|in|using|through) (?:a |one )?chain(?: |-)reaction(?: (?:that )?(?:starting|starts|beginning) (?:at|with|from) (?:the )?first(?: one)?)?$/.exec(c)
    if (chain) { chained = true; c = c.slice(0, chain.index) }
    if (/\bfirst$/.test(c)) { first = true; c = c.replace(/\s*\bfirst$/, '') }
    const use = /^use (.+?) to (.+)$/.exec(c) ?? /^(?:make|let|get|have|send) (the ball|it|.+?) (?:to )?((?:hit|strike|touch|reach|knock|finish|stop|land|go|roll|fly|float|sink|end|push|move|topple|bounce)\b.*)$/.exec(c) ?? /^(the ball|it) (?:must |should |has to |needs to )?((?:hit|strike|touch|reach|knock|finish|stop|land|go|end|push|move|bounce)\b.*)$/.exec(c), at = /^(?:throw|shoot|fire|launch|roll|send|kick|bowl) (.+?) (at|into|onto|through|over|off) (.+)$/.exec(c) ?? /^(?:land|get|put|drop|place|stop|finish|park|lob) (the ball|it|.+?) (on top of|onto|on|into|inside|in|through) (.+)$/.exec(c), tool = / (?:with|using) (.+)$/.exec(c)
    const doer = t => { const r = /^(?:it|the ball)$/.test(t) && !nouns.some(x => x.idx.length && x.m.noun === 'ball') ? { idx: [actor] } : refer(t, ctx, {}); return r && (r.idx.includes(actor) ? [actor] : r.idx.length === 1 ? r.idx : null) }
    if (use) { by = doer(use[1]); c = use[2]; if (!by) { lost(); continue } }
    else if (at) { const verb = { at: 'hit ', into: 'finish inside ', in: 'finish inside ', inside: 'finish inside ', onto: 'finish on ', on: 'finish on ', 'on top of': 'finish on ', through: 'go through ' }[at[2]]; by = doer(at[1]); c = verb ? verb + at[3] : null; if (!by || !c) { lost(); continue } }
    else if (tool && !/^collide/.test(c)) { by = doer(tool[1]); c = c.slice(0, tool.index); if (!by) { lost(); continue } }
    if (by?.[0] === actor) by = null
    // "Make the trolley move 10 cm"
    if (use && by && /^(?:move|topple|fall)/.test(c) && !/^(?:move|topple) (?:the|a|an|all|both)\b/.test(c)) { c = `move ${use[1]}${/^move/.test(c) ? c.slice(4) : ''}`.replace(/^move (.*)$/, /^(?:topple|fall)/.test(use[2]) ? 'topple $1' : 'move $1'); by = null }
    if (clause.borrow) { if (!lastVerb) { lost(); continue } c = lastVerb + ' ' + c }
    // "bounce off A into B" was cut in two at "and".
    const hit = VERBS.map(([kind, re]) => ({ kind, m: re.exec(c) })).find(x => x.m)
    if (!hit) { lost(); lastVerb = ''; continue }
    const { kind, m } = hit, want = {}
    lastVerb = kind === 'avoid' ? 'avoid' : c.split(' ')[0]
    const bail = () => { lost() }
    const push = w => { if (deadline != null) w.deadline = deadline; if (by) w.by = by; out.wants.push(w); lastKind = kind }
    if (kind === 'avoid') { const r = refer(m[1].replace(/^(?:any|a|an|even one|one) (?:of )?/, 'all '), ctx, memory); if (r) { const free = r.one?.filter(i => items[i].dynamic) ?? []; out.avoid.push(...(free.length ? free : r.idx).filter(i => i !== actor)) } else bail(); continue }
    if (kind === 'sinks' || kind === 'floats') { if (sys.water?.length) push({ kind, subject: by?.[0] ?? actor }); else bail(); by = null; continue }
    if (kind === 'stays') {
      const r = refer(m[1], ctx, memory), n = /(\d*\.?\d+|[a-z]+) ?s(?:ec(?:ond)?s?)?$/.exec(m[2] ?? '')
      if (!r || (m[2] && !n)) { bail(); continue }
      push({ kind: 'stays', subjects: r.idx.filter(i => items[i].dynamic), seconds: n ? numberOf(n[1]) ?? 0 : .1 }); if (!out.wants.at(-1).subjects.length) { out.wants.pop(); bail() } else if (!n) lost()
      continue
    }
    if (kind === 'still') { const prev = out.wants.at(-1), pool = memory.pool, r = refer(m[1], ctx, memory); if (prev?.kind === 'move' && r && prev.count === 1 && covers(prev.targets, r.idx) && covers(pool ?? [], prev.targets) && prev.targets.length > 1) { prev.mode = 'exact'; prev.say = `Move exactly 1 of ${prev.targets.length}` } else bail(); continue }
    if (kind === 'broken') {
      const every = /^(?:all|both) /.test(m[1]), noun = singularize(m[1].split(' ').at(-1)), links = [...(sys.links ?? []), ...(sys.joints ?? [])].filter(l => l.breakForce !== undefined || l.breakTorque !== undefined), fam = links.filter(l => l.type === (noun === 'spring' ? 'spring' : 'rope') || wordsOf(l.name).includes(noun))
      if (!fam.length || !/^(?:rope|string|cord|chain|cable|spring|joint|hinge)$/.test(noun)) { bail(); continue }
      push({ kind: 'broken', links: fam.map(l => l.id), count: every ? fam.length : 1, say: `Break the ${noun}${deadline != null ? ` by ${deadline} s` : ''}` }); continue
    }
    if (kind === 'through') {
      const noun = singularize(m[1].split(' ').at(-1)), gates = (world.context?.extensions?.apertures ?? []).filter(a => a.valid !== false && (sameNoun(a.kind, noun) || wordsOf(a.name).some(w => sameNoun(w, noun)) || (noun === 'gap' && /^(?:opening|slot)$/.test(a.kind))))
      if (gates.length !== 1 || !/^(?:the |a )?(?:[a-z]+ )?[a-z]+$/.test(m[1])) { bail(); continue }
      push({ kind: 'through', apertures: [gates[0].id], say: `Go through ${gates[0].name}` }); continue
    }
    if (kind === 'via') { const mem = { ...memory }, a = refer(m[1], ctx, mem), b = refer(m[2], ctx, memory); if (a?.idx.length === 1 && b?.idx.length === 1) push({ kind: 'hit', target: b.idx[0], via: a.idx[0] }); else bail(); continue }
    if (kind === 'offSupport') {
      const mem = { ...memory }, to = refer(m[2], ctx, mem), r = refer(m[1], ctx, memory)
      if (!r || !to) { bail(); continue }
      const subjects = r.idx.filter(i => items[i].dynamic && !to.idx.includes(i)), supports = to.idx
      push({ kind: 'offSupport', subjects, supports, count: r.n ?? (r.any ? 1 : subjects.length), mode: r.mode, say: `${r.idx.length === 1 ? items[r.idx[0]].name : `At least ${r.n ?? subjects.length} of ${subjects.length} ${r.said}`} off ${items[supports[0]].name}` }); continue
    }
    if (kind === 'off') { const r = refer(m[1], ctx, memory); if (!r) { bail(); continue } push({ kind: 'offAny', subjects: r.idx, count: r.n ?? r.idx.length, mode: r.mode, say: `${items[r.idx[0]].name} off what it stands on` }); continue }
    if (kind === 'near') { const r = refer(m[3], ctx, memory); if (!r) { bail(); continue } push({ kind: 'near', targets: r.idx, value: metres(m[1], m[2]), say: `Finish within ${+metres(m[1], m[2]).toFixed(2)} m of ${items[r.idx[0]].name}` }); continue }
    const r = refer(kind === 'move' || kind === 'topple' || kind === 'hit' || kind === 'press' ? m[1] : m[1], ctx, memory)
    if (!r) { bail(); continue }
    if (kind === 'press') {
      const own = (sys.triggers ?? []).filter(t => t.when?.type === 'touch' && r.idx.some(i => items[i].id === t.when.target))
      if (own.length === 1) push({ kind: 'triggered', trigger: own[0].id, target: r.idx[0], say: `Press ${items[r.idx[0]].name}` })
      else if (r.idx.every(i => items[i].dynamic) && /^push/.test(c)) push({ kind: 'move', targets: r.idx, value: .02, count: r.idx.length, mode: 'at_least' })
      else bail()
      lastHit = r.idx[0]; continue
    }
    if (kind === 'inside') { if (r.idx.some(i => i === actor)) { bail(); continue } push({ kind: 'into', targets: r.idx, noun: r.noun, say: `Finish inside ${items[r.idx[0]].name}` }); continue }
    if (kind === 'on') { push({ kind: 'onto', targets: r.idx, say: `Finish on ${items[r.idx[0]].name}` }); continue }
    if (kind === 'hit') {
      if (/^bounce off/.test(c)) { push({ kind: 'hit', target: r.idx[0] }); lastHit = r.idx[0]; if (r.idx.length > 1) { out.wants.pop(); bail() } continue }
      if (r.one || (r.idx.length > 1 && (r.any || (r.n === 1 && r.mode === 'at_least')))) push({ kind: 'hitAny', targets: r.idx, say: `Hit ${r.one ? r.noun : `any ${r.noun}`}` })
      else if (r.idx.length > 1 && (r.n == null || r.n === r.idx.length) && r.mode === 'at_least') push({ kind: 'hitAll', targets: r.idx, type: r.said })
      else if (r.idx.length === 1) { const w = { kind: 'hit', target: r.idx[0] }; if (clause.then && lastHit != null) w.after = lastHit; push(w); lastHit = r.idx[0] }
      else bail()
      if (first) out.first = lastHit
      continue
    }
    const targets = r.idx.filter(i => items[i].dynamic || kind === 'move')
    if (!targets.length || targets.some(i => !items[i].dynamic)) { bail(); continue }
    const count = r.n ?? (r.any ? 1 : targets.length)
    if (kind === 'move') {
      const amount = m[3] ? metres(m[3], m[4]) : .02, any = !m[3]
      if (/exactly|at most/.test(m[2] ?? '')) { bail(); continue }
      push({ kind: 'move', targets, count, mode: r.mode, value: amount, any, say: `Move ${count === targets.length && count === 1 ? items[targets[0]].name : `${r.mode === 'exact' ? 'exactly' : r.mode === 'at_most' ? 'at most' : 'at least'} ${count} of ${targets.length} ${r.said}`} by at least ${+amount.toFixed(2)} m` }); continue
    }
    const w = { kind: 'topple', targets, count, mode: r.mode, value: 60, down: /\bdown\b/.test(c) && r.idx.length === 1, heap: /^(?:tower|stack|pile|pyramid)$/.test(r.noun), say: targets.length === 1 ? undefined : `Knock over ${count === targets.length && count === 1 ? items[targets[0]].name : `${r.mode === 'exact' ? 'exactly' : r.mode === 'at_most' ? 'at most' : 'at least'} ${count} of ${targets.length} ${r.said}`}` }
    if (chained) { const row = nouns.find(x => x.idx.includes(targets[0]) && x.idx.length > 1); if (row) { w.chain = row.idx.filter(i => !targets.includes(i)); w.say = (w.say ?? `Knock over ${items[targets[0]].name}`) + ' by a chain reaction' } else { bail() } }
    push(w)
  }
  if (!clauses.length) out.full = false
  return out
}

// Does the check test at least this? true, false, or null when the two cannot be compared.
function holds(want, rules, ctx) {
  const group = (a, b) => a === b || (ctx.items[a]?.id.includes('.') && ctx.items[a].id.split('.')[0] === ctx.items[b]?.id.split('.')[0])
  const timed = r => want.deadline == null || r.deadline <= want.deadline + 1e-6, of = (...k) => rules.filter(r => k.includes(r.kind))
  // Some checks have no time limit at all, so nobody can add one.
  const late = list => (list.length ? (list.some(timed) ? true : /^(?:hit|broken|triggered)$/.test(list[0].kind) ? false : null) : false)
  const counts = r => {
    const have = r.targets ?? r.subjects ?? ids(r.target, r.subject), targets = want.targets ?? want.subjects, n = r.count ?? have.length, how = r.mode ?? 'at_least'
    if (want.mode === 'exact') return how === 'exact' && n === want.count && covers(have, targets) && covers(targets, have)
    if (want.mode === 'at_most') return how !== 'at_least' && n <= want.count && covers(have, targets)
    return how !== 'at_most' && n - have.filter(x => !targets.includes(x)).length >= want.count
  }
  const cause = r => (!want.by || !want.chain && !r.causedBy && r.via == null || r.causedBy?.some(i => want.by.includes(i)) || want.by.includes(r.via)) && (!want.chain || (r.causedBy?.length && r.causedBy.every(i => want.chain.includes(i))) || want.chain.includes(r.via))
  // Something else than the launch object has to do it.
  if (want.by && !['move', 'topple'].includes(want.kind) && !rules.some(r => want.by.some(i => r.via === i || r.subject === i || r.causedBy?.includes(i)))) return false
  switch (want.kind) {
    case 'move': case 'topple': {
      const floor = want.kind === 'topple' ? 45 : want.value * .97, list = of(want.kind).filter(r => r.value >= floor && counts(r))
      // One check for each part is as good as one check for all of them.
      const single = want.mode === 'at_least' && want.targets.filter(t => of(want.kind).some(r => r.value >= floor && (r.targets ?? []).includes(t) && (r.mode ?? 'at_least') !== 'at_most' && (r.count ?? r.targets.length) >= r.targets.length)).length >= want.count
      // Tipping over is moving. How much of a tower must fall is not said.
      if (!list.length && want.any && want.mode === 'at_least' && of('topple').some(r => r.value >= 30 && counts(r))) return true
      if (!list.length && want.heap && of('topple').some(r => r.value >= floor && (r.targets ?? []).some(t => want.targets.includes(t)) && (r.mode ?? 'at_least') === 'at_least' && (r.count ?? 1) > 1)) return null
      if (!list.length && want.chain && of('chain').some(r => covers(r.targets ?? r.sequence ?? [], want.targets))) return true
      if (!list.length && want.down && want.targets.every(t => of('offSupport').some(r => (r.subjects ?? [r.subject]).includes(t)))) return true
      if (!list.length && !single) return want.by && of('hit').length ? null : want.kind === 'topple' && want.targets[want.heap ? 'some' : 'every'](t => of('offSupport').some(r => (r.subjects ?? [r.subject]).includes(t))) ? null : false
      if (list.length && !list.some(cause)) return want.by || want.chain ? false : late(list)
      // Nothing in the check says what has to do the work, and the format may not be able to.
      if (want.by && list.length && !list.some(r => r.causedBy || r.via != null)) return null
      return late(list.length ? list.filter(cause) : of(want.kind))
    }
    case 'offSupport': {
      const list = of('offSupport').filter(r => want.supports.some(s => group(r.support, s)) && counts({ ...r, targets: r.subjects ?? [r.subject] }))
      return list.length ? late(list) : of('onSurface', 'afterEvent').length ? null : false
    }
    case 'offAny': return of('offSupport').some(counts) ? true : of('onSurface').length ? null : false
    case 'near': return late(of('near').filter(r => want.targets.some(t => group(r.target, t)) && r.value > 0 && r.value <= want.value * 1.01))
    case 'onto': return of('on').some(r => want.targets.some(t => group(r.target, t))) || of('onSurface').some(r => want.targets.some(t => group(r.surface, t))) ? true : of('inside', 'near').length ? null : false
    case 'into': return of('inside', 'through').length ? (of('inside').some(r => wordsOf(r.name).some(w => sameNoun(w, want.noun))) || null) : NOUNS.get(want.noun) && !NOUNS.get(want.noun).hollow && !NOUNS.get(want.noun).open && of('on').some(r => want.targets.some(t => group(r.target, t))) ? true : of('on', 'near', 'onSurface').length ? null : false
    case 'through': return of('through').some(r => r.apertures.length === 1 && r.apertures[0] === want.apertures[0]) || (of('through').length ? null : false)
    case 'hitAny': return of('hit').some(r => want.targets.includes(r.target)) || of('hitAll').some(r => r.targets.some(t => want.targets.includes(t))) || of('hitAny').some(r => covers(want.targets, r.targets)) || of('afterEvent').some(r => want.targets.includes(r.target))
    case 'triggered': return late([...of('triggered').filter(r => r.trigger === want.trigger), ...of('hit').filter(r => r.target === want.target)])
    case 'hit': {
      if (want.after != null && want.via == null) {
        const trig = of('triggered').filter(r => r.targets?.includes(want.after)).length, list = of('hit').filter(r => r.target === want.target)
        if (trig) return list.length ? late(list) : false
      }
      // "Hit A, then B" also covers the hit on A.
      if (want.via == null && want.after == null && of('hit').some(r => (r.after === want.target || r.via === want.target) && want.deadline == null)) return true
      if (want.via == null && want.after == null && of('triggered').some(r => r.targets?.includes(want.target)) && want.deadline == null) return true
      return met(want, rules, ctx)
    }
  }
  return met(want, rules, ctx)
}
