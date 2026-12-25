// Checks a pasted answer against the user's sentence.
// Afterimage reads the sentence itself (claims-read.js), measures the built world (claims-measure.js) and
// reads the goal itself (claims-goal.js). The assistant's claims only say which parts a phrase means.
//
// Every requirement ends as one of:
//   matches    measured, and right
//   mismatch   measured, and wrong. Blocks the search
//   unchecked  Afterimage cannot measure it. Never shown as fine
import { splitPromptSentences } from './coverage.js'
import { detectUnsupportedPhysics } from './scene-writers.js'
import { readSentence, tokenize } from './claims-read.js'
import { compareGoal } from './claims-goal.js'
import { findPhrase, makeContext, measureSentence, resolveParts } from './claims-measure.js'

const MAX_CLAIMS = 80, MAX_CHARS = 1200
const things = n => `${n} thing${n === 1 ? '' : 's'}`

// Physics the simulator does not have. What an assistant can build (ropes, water, belts) is measured instead,
// and a candle or a lantern that only stands there is an ordinary object.
export function missingPhysics(text) {
  const plain = String(text ?? '').replace(/\b(?:candles?|lanterns?|torch(?:es)?|matchbox(?:es)?|stoves?)\b(?![^.]*\b(?:burn|flame|lit|light|melt|heat|fire|smoke|blow)\w*)/gi, 'cylinder')
  const found = detectUnsupportedPhysics(plain)
  return found?.buildable ? null : found
}

export function checkGoalContradictions(userGoal, builtGoal, compiledGoal, world) {
  return compareGoal({ goalText: String(userGoal ?? '').trim(), builtGoal, compiled: compiledGoal, world, actor: compiledGoal?.actor }).problems
}

/**
 * state: 'matches' | 'partly_checked' | 'mismatch' | 'no_claims'
 * requirements: every reading of the sentence, { text, kind, status, detail, measured?, wanted?, parts }
 */
export function verifyClaims(userPrompt, buildResult, spec, compiledGoal = null) {
  const prompt = String(userPrompt ?? '').trim(), { sceneText, goalText } = splitPromptSentences(prompt)
  const world = buildResult.world, actor = world.items[buildResult.actor] ?? null
  const read = readSentence(sceneText), ctx = makeContext(world, actor, spec)
  const listed = (Array.isArray(spec?.claims) ? spec.claims : []).filter(c => c && typeof c === 'object'), claims = listed.slice(0, MAX_CLAIMS)
  ctx.sentence = prompt
  const { rows, bound, extras } = measureSentence(ctx, read, claims, { goalText, assumptions: spec?.assumptions })
  const goalCheck = compareGoal({ goalText, builtGoal: buildResult.goal, compiled: compiledGoal, world, actor: buildResult.actor, bound, read, prompt })

  const unsupported = missingPhysics(prompt)
  if (unsupported) rows.unshift({ kind: 'physics', text: 'physics', status: 'mismatch', detail: unsupported.reason, parts: [] })
  if (!read.mentions.length) rows.push({ kind: 'word', text: sceneText.slice(0, 80), status: 'unchecked', detail: 'Afterimage found no object it knows in this sentence', parts: [] })
  if (sceneText.length > MAX_CHARS) rows.push({ kind: 'word', text: 'the end of a long sentence', status: 'unchecked', detail: `only the first ${MAX_CHARS} characters were read`, parts: [] })

  if (world.items.length > ctx.items.length) rows.push({ kind: 'count', text: 'a very large scene', status: 'unchecked', detail: `only the first ${ctx.items.length} of ${world.items.length} parts were measured`, parts: [] })

  // Claims are pointers. A pointer to a part that is not there is an error; a phrase that is not yours is ignored.
  const remarks = []
  for (const c of claims) {
    const { missing } = resolveParts(ctx, c.parts), phrase = String(c.phrase ?? '').slice(0, 120)
    if (missing.length) rows.push({ kind: 'object', text: phrase, status: read.mentions.some(m => m.ok && findPhrase(read.tokens, phrase).some(([a, b]) => m.at >= a && m.at < b)) ? 'unchecked' : 'mismatch', detail: `the claim lists missing part(s): ${missing.slice(0, 5).join(', ')}`, parts: [] })
    else if (!findPhrase(read.tokens, phrase).length && !findPhrase(tokenize(prompt), phrase).length) remarks.push(`Ignored a claim about "${phrase}", which is not in your sentence`)
  }
  if (extras.length) remarks.push(`Also in the scene, but not tied to your sentence: ${extras.slice(0, 6).join(', ')}${extras.length > 6 ? ` and ${extras.length - 6} more` : ''}`)

  // Say each thing once, worst news first for the same words.
  const seen = new Set(), requirements = rows.filter(r => { const key = [r.kind, r.text, r.status, r.detail].join('|'); return !seen.has(key) && seen.add(key) })
  const wrong = requirements.filter(r => r.status === 'mismatch'), open = requirements.filter(r => r.status === 'unchecked')
  const notChecked = open.map(r => `${r.text}: ${r.detail}`)
  if (goalText && goalCheck.status === 'unchecked') notChecked.push(goalCheck.detail)
  if (extras.length) notChecked.push(remarks.at(-1))

  const hasClaims = claims.length > 0, bad = wrong.length + goalCheck.problems.length
  const state = !hasClaims ? 'no_claims' : bad ? 'mismatch' : notChecked.length ? 'partly_checked' : 'matches'

  // One mark per word: the worst result that covers it.
  const rank = { mismatch: 3, unchecked: 2, matches: 1 }, mark = read.tokens.map(() => null)
  for (const r of requirements) if (r.from != null) for (let i = r.from; i < r.to; i++) if ((rank[r.status] ?? 0) > (rank[mark[i]] ?? 0)) mark[i] = r.status
  const spare = new Set(read.unread.flatMap(u => Array.from({ length: u.to - u.from }, (_, i) => u.from + i)))
  const sentenceTokens = read.tokens.map((t, i) => ({ t, i })).filter(({ t }) => /[a-z0-9]/.test(t.t)).map(({ t, i }) => {
    const status = !hasClaims ? 'unchecked' : mark[i] ?? (spare.has(i) ? 'unchecked' : null)
    return { text: sceneText.slice(t.start, t.end), start: t.start, end: t.end, status, isNumber: t.n != null, needsCover: status !== null && status !== 'matches', covered: status === null || status === 'matches' }
  })
  // Without claims, name the words that nothing in the scene answers.
  const lost = hasClaims ? [] : read.mentions.map(m => sceneText.slice(read.tokens[m.at].start, read.tokens[m.at].end))

  const row = r => ({
    phrase: r.text, ok: r.status === 'matches', status: r.status, kind: r.kind, spans: r.start == null ? [] : [[r.start, r.end]],
    reasons: r.status === 'matches' ? [] : [r.detail], notes: r.status === 'matches' ? [r.detail] : [], partIds: r.parts ?? [], relation: r.relation ?? null,
    measured: r.measured ?? null, wanted: r.wanted ?? null,
    summary: `${r.text}: ${r.status === 'matches' ? 'yes' : r.status === 'mismatch' ? 'no' : 'not checked'}, ${r.detail}`,
  })
  const good = requirements.length - wrong.length - open.length
  const summary = {
    no_claims: 'This answer was not checked against your sentence',
    mismatch: `${things(bad)} ${bad === 1 ? 'does' : 'do'} not match, ${good} measured and right`,
    partly_checked: `Matches, with ${things(notChecked.length)} not checked`,
    matches: `Matches: all ${good} measured`,
  }[state]
  return {
    mode: hasClaims ? 'claims_checked' : 'unchecked_no_claims', state, hasClaims, summary, banner: hasClaims ? null : summary, sceneText, goalText,
    passed: state === 'matches', hasUnbuilt: state === 'mismatch' || state === 'no_claims',
    requirements, notChecked, goalCheck, remarks,
    // Kept for older readers: only measured results, so nothing unmeasured can look like a yes or a no.
    claims: hasClaims ? requirements.filter(r => r.status !== 'unchecked').map(row) : [],
    unchecked: requirements.filter(r => r.status === 'unchecked').map(row),
    sentenceTokens, uncoveredWords: lost, uncoveredNumbers: hasClaims ? [] : sentenceTokens.filter(t => t.isNumber).map(t => t.text),
    goalContradictions: goalCheck.problems,
  }
}

// The user's sentence with the parts that do not match, or were not checked, underlined.
export function renderHighlightedSentenceHtml(claimReport, escapeFn) {
  if (!claimReport || !claimReport.sceneText) return ''
  const text = claimReport.sceneText
  const tokens = claimReport.sentenceTokens || []
  let out = '', cursor = 0
  for (const t of tokens) {
    if (t.start > cursor) out += escapeFn(text.slice(cursor, t.start))
    if (!t.covered && t.needsCover) {
      const tip = t.status === 'unchecked' ? 'Afterimage did not check this' : 'The scene does not match this'
      out += '<u class="uncovWord' + (t.isNumber ? ' num' : '') + (t.status === 'unchecked' ? ' notChecked' : '') + '" title="' + tip + '">' + escapeFn(t.text) + '</u>'
    } else {
      out += escapeFn(t.text)
    }
    cursor = t.end
  }
  if (cursor < text.length) out += escapeFn(text.slice(cursor))
  if (claimReport.goalText) {
    const goalBad = (claimReport.goalContradictions || []).length > 0
    out += '. ' + (goalBad
      ? '<u class="uncovWord goalBad" title="' + escapeFn(claimReport.goalContradictions.join(' ')) + '">' + escapeFn(claimReport.goalText) + '</u>'
      : escapeFn(claimReport.goalText))
  }
  return out
}
