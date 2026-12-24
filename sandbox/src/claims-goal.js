// Compares the assistant's goal checks with the user's goal sentence, as the app itself reads it.
import { compileScenario } from './scenario.js'
import { vocabulary, describe } from './language.js'
import { worldAABB } from './preflight.js'
import { groupAABB } from './placements.js'
import { NOUNS, sameNoun, singularize, wordsOf } from './claims-read.js'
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
    case 'offSupport': case 'onSurface': { const where = want.kind === 'offSupport' ? 'support' : 'surface'; return of(want.kind).some(r => samePart(r[where], want[where]) && (!want.stop || r.stop) && counted(r, T, want.count ?? T.length, want.mode ?? 'at_least')) }
    case 'near': return of('near').some(r => samePart(r.target, want.target) && r.value > 0 && r.value <= want.value * 1.01)
    case 'on': return of('on').some(r => samePart(r.target, want.target) && (!want.stop || r.stop)) || of('onSurface').some(r => samePart(r.surface, want.target) && counted(r, [ctx.actor], 1, 'at_least') && (!want.stop || r.stop))
    case 'inside': return of('inside').some(r => (!want.stop || r.stop) && ['x', 'y', 'z'].every(k => r.bounds?.[k + 'Min'] >= want.bounds[k + 'Min'] - .12 && r.bounds?.[k + 'Max'] <= want.bounds[k + 'Max'] + .12))
    case 'through': return of('through').some(r => covers(r.apertures, want.apertures)) && (want.boundKind !== 'hit' || of('through').some(r => r.boundTarget == null || r.boundTarget === want.boundTarget))
    case 'avoidAperture': return of('avoidAperture').some(r => covers(r.apertures, want.apertures) && (r.scope === want.scope || r.scope === 'always'))
    case 'travel': case 'rise': return of(want.kind).some(r => r.value >= want.value * .99)
    case 'crossGap': return of('crossGap').some(r => r.axis === want.axis && r.gapMin <= want.gapMin + .15 && r.gapMax >= want.gapMax - .15 && r.groundY >= (want.groundY ?? 0) - .05)
    case 'afterEvent': return of('afterEvent').some(r => r.subject === want.subject && r.target === want.target && r.event === want.event && r.threshold >= want.threshold * .99)
  }
  return null // a rule this version does not know how to compare
}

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
export function compareGoal({ goalText, builtGoal, compiled, world, actor, bound = [], read = null }) {
  const lines = (compiled?.rules ?? []).map(r => say(r, world.items)), items = world.items
  const base = { lines, problems: [], userRules: [], status: 'none', detail: '' }
  if (!goalText) return base
  const problems = base.problems
  if (builtGoal && !goalsMatch(goalText, builtGoal)) problems.push(`Goal changed: you asked "${goalText}", built scene used "${builtGoal}".`)
  if (!compiled?.rules?.length) return { ...base, status: problems.length ? 'mismatch' : 'unchecked', detail: 'The app could not turn this goal into a check.' }
  const ctx = { world, items, actor: compiled.actor ?? actor }, rules = compiled.rules
  problems.push(...impossible(rules, ctx).map(x => `Goal contradiction: ${x}.`))

  // Read the goal without the assistant's checks. Names may come from the user's own words.
  const ext = world.context?.extensions ?? {}, clean = { ...world, context: { ...world.context, extensions: { ...ext, builder: { ...ext.builder, goalChecks: undefined, goal: undefined } } } }
  const strict = vocabulary(world), nouns = (read?.mentions ?? []).map(m => ({ m, idx: (bound[m.index] ?? []).flatMap(x => x.bodies).map(o => items.indexOf(o)).filter(i => i >= 0) }))
  const main = x => x.idx.reduce((a, b) => items[a].size[0] * items[a].size[2] >= items[b].size[0] * items[b].size[2] ? a : b)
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
    if (parsed.actor !== ctx.actor) problems.push(`Goal contradiction: your goal launches "${items[parsed.actor].name}", but the scene launches "${items[ctx.actor].name}".`)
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
  problems.push(...contradictions(goalText, rules, { ...ctx, nouns }))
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
    [/^(?:hit|strike)\b/, 'be hit', ['hit', 'hitAny', 'hitAll', 'afterEvent']],
    [/^(?:land|finish|stop|end|come to rest)\b.*\bon\b/, 'end up on something', ['on', 'onSurface', 'near', 'inside']],
    [/^(?:stop|finish|end|come to rest|stay)\b/, 'stop or finish somewhere', ['near', 'on', 'onSurface', 'inside', 'avoid', ...(/\baway\b/.test(wanted) ? ['travel'] : [])]],
    [/\b(?:jump|fly|leap|go|get|pass)\b.*\bover\b/, 'go over something', ['rise', 'crossGap', 'through', 'hit', 'near', 'on', 'onSurface', 'inside']],
    [/\binto\b/, 'end up inside or against something', ['inside', 'through', 'hit', 'hitAny', 'hitAll', 'near', 'on', 'onSurface']],
    [/\bthrough\b/, 'go through something', ['through']],
  ].find(([re]) => re.test(wanted))
  if (verbs && !has(...verbs[2])) return [...out, `Goal contradiction: something must ${verbs[1]}, but the check only tests "${kinds}".`]
  if (/\b(?:knock|tip)\b[^.]*\bover\b(?!\s+(?:the|a)\s+(?:line|edge|wall|fence))|\btopple/.test(wanted) && !has('topple') && !(has('offSupport') && /\b(?:stack|tower|pile)\b/.test(wanted))) return [...out, `Goal contradiction: something must fall over, but the check only tests "${kinds}".`]
  for (const r of act) if (r.kind === 'topple' && r.value < 45) out.push(`Goal contradiction: tilting ${r.value}° is not falling over.`)
  // How many
  const all = /\b(?:all|every|each|both)\b/.test(wanted), group = act.filter(r => (r.targets ?? r.subjects)?.length || r.count != null)
  for (const r of group) if (all && r.kind !== 'hitAny' && r.kind !== 'chain' && ((r.mode ?? 'at_least') === 'at_most' || (r.count ?? r.targets?.length ?? 1) < Math.max(2, [...good.set].filter(i => items[i].dynamic || r.kind === 'hitAll').filter(i => i !== ctx.actor).length))) out.push(`Goal contradiction: the sentence says "all", but the check is "${say(r, items)}".`)
  if (all && has('hitAny')) out.push('Goal contradiction: the sentence says "all", but one hit is enough for the check.')
  const count = /\b(exactly|at least|at most)?\s*(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?!m\b|cm\b|met|cent|s\b|sec|deg|kg\b)(?:of\s+the\s+)?[a-z]+/.exec(wanted)
  if (count && group.length) {
    const n = /^\d/.test(count[2]) ? +count[2] : ['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'].indexOf(count[2]), mode = { exactly: 'exact', 'at most': 'at_most' }[count[1]] ?? 'at_least'
    if (!group.some(r => (mode === 'at_least' ? (r.mode ?? 'at_least') !== 'at_most' && (r.count ?? r.targets?.length ?? 1) >= n : r.mode === mode && r.count === n))) out.push(`Goal contradiction: sentence asks for "${count[1] ?? 'at least'} ${n}", but goal_checks checks "${group.map(r => `${r.mode ?? 'at_least'} ${r.count}`).join(', ')}".`)
  }
  const limit = /\b(?:within|in under|in less than|by)\s+(\d*\.?\d+)\s*s(?:ec|econds?)?\b/.exec(wanted)
  if (limit && !rules.some(r => r.deadline <= +limit[1])) out.push(`Goal contradiction: the sentence sets a limit of ${limit[1]} s, but the check does not.`)
  if (/\bthen\b/.test(wanted) && act.filter(r => r.kind === 'hit').length > 1 && !act.some(r => r.after != null)) out.push('Goal contradiction: the sentence gives an order, but the check does not.')
  // The check must look at what the goal names.
  const free = /\b(?:escape|leave|get out|get away|exit|clear|below|fall)\b/.test(wanted) || /^launch\b/.test(wanted), named = [...good.set].filter(i => i !== ctx.actor), looks = new Set(act.flatMap(touched).concat(rules.flatMap(touched)))
  const area = act.some(r => ['inside', 'through', 'crossGap'].includes(r.kind)) || (has('rise') && /\bover\b/.test(wanted))
  if (!out.length && named.length && !free && !area && !named.some(i => looks.has(i) || [...looks].some(j => items[j].id.includes('.') && items[j].id.split('.')[0] === items[i].id.split('.')[0]))) out.push(`Goal contradiction: your goal names ${[...new Set(named.map(i => items[i].name))].slice(0, 3).join(', ')}, but no check looks at it.`)
  return out
}
