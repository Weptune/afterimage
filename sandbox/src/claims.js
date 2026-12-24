// Verifiable claims checker for AI-authored `afterimage-scene` v1 answers.
// Replaces brittle noun/stopword guessing with:
//   1. Measuring every claim the assistant returns directly in the compiled physics scene
//      (exact count, relation, size, distance, angle, gravity, wind, opening, mass, dynamic).
//   2. Checking every claim against the user's sentence (phrase presence, number honesty,
//      uncovered content words & numbers -> underlined on screen).
//   3. Flagging goal contradictions (e.g. hitting an object the sentence says to avoid,
//      or a goal count/mode that contradicts the user's sentence).
//   4. Never falling back to green when claims are absent ("This answer was not checked against your sentence").
import { worldAABB } from './preflight.js'
import { distXZ, aabbGap, groupAABB, evaluateRelation } from './placements.js'
import { splitPromptSentences, goalsMatch } from './coverage.js'

const NUM_WORDS = {
  zero: 0, no: 0, none: 0, one: 1, two: 2, both: 2, pair: 2, three: 3, four: 4, five: 5,
  six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12,
  thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19, twenty: 20,
}

// Pure grammatical connecting words that never need to be claimed on their own.
// Notice: NO physical nouns (table, bridge, hill, corridor, floor, room, etc.) are skipped here!
const CONNECTING_WORDS = new Set([
  'a', 'an', 'the', 'and', 'or', 'but', 'with', 'of', 'in', 'on', 'at', 'to', 'from', 'by', 'for',
  'is', 'are', 'was', 'were', 'be', 'been', 'being', 'has', 'have', 'had', 'there', 'here',
  'it', 'its', 'them', 'they', 'their', 'this', 'that', 'these', 'those', 'which', 'who', 'where',
  'so', 'as', 'than', 'then', 'into', 'onto', 'off', 'up', 'down', 'out', 'just', 'very', 'also',
  'build', 'make', 'create', 'place', 'put', 'set', 'scene', 'world', 'setup',
  'each', 'some', 'any', 'all', 'without', 'not', 'do', 'does', 'can', 'could', 'will', 'should', 'must', 'want', 'get',
])

function singularize(w) {
  const s = String(w || '').toLowerCase()
  if (s.endsWith('boxes')) return s.slice(0, -2)
  if (s.endsWith('dominoes')) return 'domino'
  if (s.endsWith('ies') && s.length > 4) return s.slice(0, -3) + 'y'
  if (s.endsWith('es') && /(?:ch|sh|x|z|s)es$/.test(s)) return s.slice(0, -2)
  if (s.endsWith('s') && !s.endsWith('ss') && s.length > 3) return s.slice(0, -1)
  return s
}

function normPhrase(s) {
  return String(s || '').toLowerCase().replace(/[’']/g, "'").replace(/\s+/g, ' ').trim()
}

// Extract numbers + units from a phrase so we can catch lying claims
// (e.g. calling 2 hurdles "three hurdles", or claiming 0.9 m for "40 cm high").
export function extractPhraseNumbers(phrase) {
  const s = String(phrase || '').toLowerCase().replace(/[’']/g, "'")
  const out = []
  // 1. Measurements with explicit units (cm, m, kg, deg/°, m/s²)
  const unitRanges = []
  const unitRe = /\b(\d+(?:\.\d+)?)\s*(cm|centimet(?:er|re)s?|m\/s[²2]|m|met(?:er|re)s?|kg|kilograms?|deg(?:rees?)?|°|s|sec(?:onds?)?)\b/gi
  let m
  while ((m = unitRe.exec(s))) {
    const rawVal = Number(m[1])
    const u = m[2].toLowerCase()
    unitRanges.push([m.index, m.index + m[0].length])
    if (u.startsWith('cm') || u.startsWith('centimet')) {
      out.push({ kind: 'length_m', value: rawVal / 100, raw: m[0], context: s.slice(Math.max(0, m.index - 18), Math.min(s.length, m.index + m[0].length + 18)) })
    } else if (u.startsWith('m/s')) {
      out.push({ kind: 'accel', value: rawVal, raw: m[0], context: s.slice(Math.max(0, m.index - 18), Math.min(s.length, m.index + m[0].length + 18)) })
    } else if (u === 'm' || u.startsWith('met')) {
      out.push({ kind: 'length_m', value: rawVal, raw: m[0], context: s.slice(Math.max(0, m.index - 18), Math.min(s.length, m.index + m[0].length + 18)) })
    } else if (u.startsWith('kg') || u.startsWith('kilo')) {
      out.push({ kind: 'mass_kg', value: rawVal, raw: m[0], context: s.slice(Math.max(0, m.index - 18), Math.min(s.length, m.index + m[0].length + 18)) })
    } else if (u.startsWith('deg') || u === '°') {
      out.push({ kind: 'angle_deg', value: rawVal, raw: m[0], context: s.slice(Math.max(0, m.index - 18), Math.min(s.length, m.index + m[0].length + 18)) })
    } else if (u === 's' || u.startsWith('sec')) {
      out.push({ kind: 'time_s', value: rawVal, raw: m[0], context: s.slice(Math.max(0, m.index - 18), Math.min(s.length, m.index + m[0].length + 18)) })
    }
  }
  const inUnitRange = idx => unitRanges.some(([a, b]) => idx >= a && idx < b)

  // 2. Bare digit counts (not inside a unit range and not part of an ordinal like "1st" or id "#1")
  const digitRe = /(?<![#.\d])\b(\d+)\b(?!\s*(?:st|nd|rd|th)\b)/g
  while ((m = digitRe.exec(s))) {
    if (inUnitRange(m.index)) continue
    out.push({ kind: 'count', value: Number(m[1]), raw: m[1], context: s.slice(Math.max(0, m.index - 10), Math.min(s.length, m.index + m[0].length + 16)) })
  }

  // 3. Number words (zero/one..twenty, both, pair, no <noun>)
  const wordRe = /\b(zero|one|two|both|pair|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|no)\b/gi
  while ((m = wordRe.exec(s))) {
    const w = m[1].toLowerCase()
    // Skip "one" in idioms like "one end" or "the last one" (pronoun, not object count)
    const after = s.slice(m.index + m[0].length).trim()
    const before = s.slice(0, m.index).trim()
    if (w === 'one' && (/^(?:end|side|another|of)\b/.test(after) || /\b(?:last|first|other|middle|that|this|which)$/.test(before))) continue
    if (w === 'no' && !/^[a-z]{3,}/.test(after)) continue
    out.push({ kind: 'count', value: NUM_WORDS[w], raw: w, context: s.slice(Math.max(0, m.index - 10), Math.min(s.length, m.index + m[0].length + 16)) })
  }
  return out
}

// Resolve a part reference string (exact id, group prefix "tbl", repeat prefix "dom", "actor", or opening id).
function resolveRef(ref, world, actor, openings, spec) {
  const key = String(ref || '').trim()
  if (!key) return { bodies: [], openings: [], isGroup: false, missing: true }
  if (key.toLowerCase() === 'actor' && actor) return { bodies: [actor], openings: [], isGroup: false, missing: false }
  if (key.toLowerCase() === 'floor' || key.toLowerCase() === 'ground') return { bodies: [], openings: [], isFloor: true, isGroup: false, missing: false }

  const items = world.items || []
  const exactBody = items.find(o => o.id === key)
  if (exactBody) return { bodies: [exactBody], openings: [], isGroup: false, missing: false }

  const exactOp = openings.find(a => a.id === key || a.name?.toLowerCase() === key.toLowerCase())
  if (exactOp) return { bodies: [], openings: [exactOp], isGroup: false, missing: false }

  // Group prefix (e.g. "tbl" -> "tbl.top", "tbl.leg_1"...)
  const grpBodies = items.filter(o => o.id.startsWith(key + '.'))
  const grpOps = openings.filter(a => a.id.startsWith(key + '.'))
  if (grpBodies.length || grpOps.length) {
    return { bodies: grpBodies, openings: grpOps, isGroup: true, missing: false }
  }

  // Repeat prefix (e.g. "dom" -> "dom_1", "dom_2"..., or "stairs" -> "stairs_step_1"...)
  const repBodies = items.filter(o => o.id.startsWith(key + '_'))
  if (repBodies.length) {
    return { bodies: repBodies, openings: [], isGroup: false, isRepeat: true, missing: false }
  }

  // Exact name match fallback
  const byName = items.filter(o => (o.name || '').toLowerCase() === key.toLowerCase())
  if (byName.length) return { bodies: byName, openings: [], isGroup: false, missing: false }

  // Declared group id in spec (even if expanded)
  const declaredGroup = (spec?.groups || []).some(g => g.id === key)
  if (declaredGroup) return { bodies: grpBodies, openings: grpOps, isGroup: true, missing: !grpBodies.length && !grpOps.length }

  return { bodies: [], openings: [], isGroup: false, missing: true }
}

function resolvePartsList(refs, world, actor, openings, spec) {
  const arr = Array.isArray(refs) ? refs : (refs != null ? [refs] : [])
  const bodies = [], ops = [], missing = []
  let logicalCount = 0
  const seenBodyIds = new Set()
  const seenOpIds = new Set()
  for (const r of arr) {
    const res = resolveRef(r, world, actor, openings, spec)
    if (res.missing) {
      missing.push(String(r))
      continue
    }
    if (res.isGroup) {
      logicalCount += 1
    } else {
      logicalCount += Math.max(res.bodies.length, res.openings.length)
    }
    for (const b of res.bodies) {
      if (!seenBodyIds.has(b.id)) { seenBodyIds.add(b.id); bodies.push(b) }
    }
    for (const op of res.openings) {
      if (!seenOpIds.has(op.id)) { seenOpIds.add(op.id); ops.push(op) }
    }
  }
  return { bodies, openings: ops, missing, logicalCount }
}

// Find phrase location(s) inside userText (case-insensitive, flexible whitespace/punctuation).
function findPhraseSpans(userText, phrase) {
  const p = normPhrase(phrase)
  if (!p) return []
  // Build regex escaping special chars and allowing flexible whitespace
  const tokens = p.split(/\s+/).map(t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  const re = new RegExp(tokens.join('[\\s,;-]+'), 'gi')
  const spans = []
  let m
  while ((m = re.exec(userText))) {
    spans.push([m.index, m.index + m[0].length])
    if (m[0].length === 0) re.lastIndex++
  }
  return spans
}

// The assistant is being checked, so it may ask for a tighter tolerance but never a looser one.
function cappedTol(asked, limit) {
  const t = Number(asked)
  return asked != null && Number.isFinite(t) && t >= 0 ? Math.min(t, limit) : limit
}

// Placement words in a phrase, and the measured relations that can prove them.
const ON = ['on', 'on_top_of', 'resting_on', 'on_slope', 'at_top_of', 'on_top', 'at_bottom_of', 'across', 'spanning', 'on_far_side', 'stacked', 'inside']
const PLACEMENT_WORDS = [
  [/\bin front of\b/, 'in front of', ['in_front_of']],
  [/\bbehind\b/, 'behind', ['behind', 'on_far_side']],
  [/\bbetween\b/, 'between', ['between']],
  [/\binside\b/, 'inside', ['inside']],
  [/\b(?:above|hanging over)\b/, 'above', ['above', 'hanging_above', 'across', 'spanning']],
  [/\b(?:below|under|underneath|beneath)\b/, 'under', ['below', 'under']],
  [/\b(?:next to|beside)\b/, 'next to', ['next_to', 'beside', 'near']],
  [/\bleaning\b/, 'leaning', ['leaning_on', 'leaning_against']],
  [/\b(?:on top of|(?:resting|sitting|standing|balanced|perched|placed|lying) on|on (?:a|an|each|another|it)\b)/, 'on', ON],
]
const relationName = r => String(r || '').toLowerCase().replace(/[\s-]+/g, '_')

const SAME_THING = [
  ['ball', 'sphere', 'marble', 'puck'], ['box', 'crate', 'cube', 'block', 'brick'],
  ['cylinder', 'pillar', 'column', 'post', 'pole', 'can', 'barrel', 'drum', 'log', 'pin', 'peg', 'cup', 'glass', 'bottle'],
  ['ramp', 'slope', 'hill', 'incline', 'wedge', 'slide'], ['plank', 'board', 'beam', 'seesaw', 'plate', 'tray'],
  ['wall', 'barrier', 'fence', 'panel', 'divider', 'screen'], ['domino'], ['platform', 'shelf', 'ledge', 'table', 'desk', 'step', 'stage', 'counter'],
]
const wordsOf = text => String(text || '').toLowerCase().split(/[^a-z]+/).map(singularize).filter(w => w.length >= 3 && !CONNECTING_WORDS.has(w) && !Object.hasOwn(NUM_WORDS, w))
// Compares words with the name, id and kind of a part. A part's name is what the user sees on screen.
const partWords = o => new Set([...wordsOf(o.name), ...wordsOf(o.id), ...wordsOf(o.kind)])
const sameThing = (a, b) => a === b || SAME_THING.some(g => g.includes(a) && g.includes(b))

// Check ONE claim against the user sentence and the compiled world.
// `verifiedSubMeasures` (optional, from pass 1) lets a compound relation claim
// like "A crate resting on a 22 degree ramp" or "A plate and two forks sitting on a table"
// rely on an already-verified sub-claim covering "a 22 degree ramp" or "two forks"
// without weakening number honesty when no sub-claim verifies that number!
function evaluateSingleClaim(claim, userText, world, actor, openings, spec, verifiedSubMeasures = []) {
  const phrase = String(claim?.phrase || '').trim()
  if (!phrase) {
    return { phrase: '(missing phrase)', ok: false, spans: [], summary: '(missing phrase): no — claim must quote a phrase from your sentence', reasons: ['Claim missing "phrase"'] }
  }
  const spans = findPhraseSpans(userText, phrase)
  const reasons = []
  const notes = []

  if (!spans.length) {
    reasons.push(`phrase "${phrase}" does not appear in your sentence`)
  }

  const phraseNums = extractPhraseNumbers(phrase)
  const items = world.items || []
  const sys = world.systems || { joints: [], fields: [], agents: [] }

  // Helper: check whether a number from this claim's phrase is already verified by a
  // strictly shorter TRUE sibling sub-claim whose phrase sits inside this claim's phrase.
  const pLow = normPhrase(phrase)
  const coveredByVerifiedSub = (kind, value) => verifiedSubMeasures.some(sub =>
    sub.phraseLow !== pLow && pLow.includes(sub.phraseLow) &&
    sub.verified.some(v => v.kind === kind && Math.abs(v.value - value) <= Math.max(0.05, Math.abs(value) * 0.08)))

  // Resolve claim.parts and claim.of (for compound relation claims)
  const hasPartsField = claim.parts !== undefined
  const resolved = hasPartsField ? resolvePartsList(claim.parts, world, actor, openings, spec) : { bodies: [], openings: [], missing: [], logicalCount: 0 }
  if (resolved.missing.length) {
    reasons.push(`missing part(s): ${resolved.missing.join(', ')}`)
  }
  const ofResolved = claim.of !== undefined ? resolvePartsList(claim.of, world, actor, openings, spec) : null

  const verifiedHere = []

  // 1. Count checks & number-honesty check!
  const phraseCounts = phraseNums.filter(n => n.kind === 'count')
  const explicitCount = claim.count !== undefined ? Number(claim.count) : undefined

  if (explicitCount !== undefined) {
    if (!Number.isInteger(explicitCount) || explicitCount < 0) {
      reasons.push(`invalid count "${claim.count}"`)
    } else if (explicitCount === 0) {
      // Negative/exclusion claim (e.g. "no goalkeeper"): verify 0 matching parts exist in the ENTIRE scene!
      const negWord = phrase.toLowerCase().match(/\b(?:no|zero|without(?:\s+any|\s+a)?)\s+([a-z][a-z-]{2,})\b/)?.[1]
      if (negWord) {
        const stem = singularize(negWord)
        const bad = items.filter(o =>
          normPhrase(o.name).split(/[^a-z]+/).some(t => singularize(t) === stem) ||
          normPhrase(o.id).split(/[^a-z]+/).some(t => singularize(t) === stem))
        if (bad.length) reasons.push(`excluded "${negWord}" is still present (${bad.map(o => o.name).join(', ')})`)
        else { notes.push('0 found'); verifiedHere.push({ kind: 'count', value: 0 }) }
      } else if (resolved.logicalCount !== 0) {
        reasons.push(`expected 0, found ${resolved.logicalCount}`)
      } else {
        notes.push('0 found')
        verifiedHere.push({ kind: 'count', value: 0 })
      }
    } else {
      const actual = resolved.logicalCount
      if (actual !== explicitCount) {
        reasons.push(`expected ${explicitCount}, found ${actual}`)
      } else {
        notes.push(`${actual} found`)
        verifiedHere.push({ kind: 'count', value: actual })
      }
    }
  }

  // Phrase count vs claim/scene count honesty check (catches "three hurdles" claimed with 2 parts!)
  if (phraseCounts.length === 1) {
    const wantN = phraseCounts[0].value
    const subVerified = coveredByVerifiedSub('count', wantN)
    const ofMatches = Boolean(claim.relation && ofResolved && !ofResolved.missing.length && ofResolved.logicalCount === wantN)
    if (explicitCount !== undefined && explicitCount !== wantN && !subVerified) {
      reasons.push(`phrase says ${wantN}, but claim count is ${explicitCount}`)
    } else if (explicitCount === undefined && hasPartsField) {
      if (wantN === 0) {
        if (resolved.logicalCount !== 0) reasons.push(`phrase says 0, found ${resolved.logicalCount}`)
      } else if (resolved.logicalCount !== wantN && !subVerified && !ofMatches) {
        reasons.push(`phrase says ${wantN}, found ${resolved.logicalCount}`)
      } else if (resolved.logicalCount === wantN) {
        notes.push(`${wantN} found`)
        verifiedHere.push({ kind: 'count', value: wantN })
      }
    } else if (explicitCount === undefined && !hasPartsField && wantN > 0 && claim.gravity === undefined && claim.wind === undefined && !subVerified) {
      reasons.push(`phrase says ${wantN}, but claim lists no parts/count to verify`)
    }
  } else if (phraseCounts.length > 1 && explicitCount !== undefined) {
    if (!phraseCounts.some(n => n.value === explicitCount) && !phraseCounts.every(n => coveredByVerifiedSub('count', n.value))) {
      reasons.push(`claim count ${explicitCount} does not match numbers in phrase (${phraseCounts.map(n => n.value).join(', ')})`)
    }
  }

  // 2. Dimensional / physical measurement honesty check (length, mass, angle)
  const phraseLengths = phraseNums.filter(n => n.kind === 'length_m')
  const phraseAngles = phraseNums.filter(n => n.kind === 'angle_deg')
  const phraseMasses = phraseNums.filter(n => n.kind === 'mass_kg')

  for (const pl of phraseLengths) {
    if (coveredByVerifiedSub('length_m', pl.value)) continue
    const isDistCtx = /\b(?:away|apart|ahead|beyond|from|distance|between|gap)\b/i.test(pl.context) || /\b(?:away|apart|ahead|beyond)\b/i.test(phrase)
    const isSizeCtx = /\b(?:high|tall|wide|long|thick|deep|radius|diameter|height|width|depth|step|wall|ledge|plank|ramp|box|cube|pillar)\b/i.test(pl.context)
    if (isDistCtx && !claim.distance && !claim.size) {
      reasons.push(`phrase states ${pl.raw} distance, but claim omits "distance" measurement`)
    } else if (isSizeCtx && !claim.size && !claim.distance && !claim.opening) {
      reasons.push(`phrase states ${pl.raw} size, but claim omits "size" measurement`)
    }
  }

  // 3. Measure claim.size
  if (claim.size) {
    const szList = Array.isArray(claim.size) ? claim.size : [claim.size]
    for (const s of szList) {
      const axRaw = String(s.axis ?? 'y').toLowerCase()
      const ax = axRaw === 'x' || axRaw === 'width' || axRaw === '0' ? 0 : axRaw === 'z' || axRaw === 'depth' || axRaw === '2' ? 2 : 1
      const want = Number(s.value)
      if (!Number.isFinite(want) || want <= 0) { reasons.push('invalid size value'); continue }
      // Check against phrase length if phrase mentions one!
      if (phraseLengths.length && !phraseLengths.some(pl => Math.abs(pl.value - want) <= Math.max(0.03, pl.value * 0.08))) {
        reasons.push(`size ${want} m contradicts phrase (${phraseLengths.map(pl => pl.raw).join(', ')})`)
        continue
      }
      if (!resolved.bodies.length) { reasons.push('no part to measure size'); continue }
      const tol = cappedTol(s.tol, Math.max(0.05, want * 0.12))
      const measured = resolved.bodies.map(b => {
        const bb = worldAABB(b)
        const span = bb.max[ax] - bb.min[ax]
        const raw = b.size?.[ax] ?? span
        return Math.abs(raw - want) <= Math.abs(span - want) ? raw : span
      })
      const best = measured.reduce((a, b) => Math.abs(a - want) <= Math.abs(b - want) ? a : b)
      if (Math.abs(best - want) > tol) {
        reasons.push(`measured ${'xyz'[ax]}-size ${best.toFixed(2)} m (expected ${want.toFixed(2)} m)`)
      } else {
        notes.push(`${'xyz'[ax]}=${best.toFixed(2)} m`)
        verifiedHere.push({ kind: 'length_m', value: want })
      }
    }
  }

  // 4. Measure claim.distance
  if (claim.distance) {
    const dSpec = claim.distance
    const want = Number(dSpec.value)
    if (!Number.isFinite(want) || want < 0) {
      reasons.push('invalid distance value')
    } else {
      if (phraseLengths.length && !phraseLengths.some(pl => Math.abs(pl.value - want) <= Math.max(0.05, pl.value * 0.08))) {
        reasons.push(`distance ${want} m contradicts phrase (${phraseLengths.map(pl => pl.raw).join(', ')})`)
      }
      const fromRes = resolveRef(dSpec.from || 'actor', world, actor, openings, spec)
      if (fromRes.missing || (!fromRes.bodies.length && !fromRes.openings.length)) {
        reasons.push(`distance reference "${dSpec.from}" not found`)
      } else if (!resolved.bodies.length && !resolved.openings.length) {
        reasons.push('no target part to measure distance')
      } else {
        const ptOf = r => r.bodies.length ? groupAABB(r.bodies).center : [(r.openings[0].xMin + r.openings[0].xMax) / 2, (r.openings[0].yMin + r.openings[0].yMax) / 2, (r.openings[0].zMin + r.openings[0].zMax) / 2]
        const pFrom = ptOf(fromRes)
        const pTo = ptOf(resolved)
        const centerDist = distXZ(pFrom, pTo)
        const edgeDist = (fromRes.bodies.length && resolved.bodies.length)
          ? aabbGap(groupAABB(fromRes.bodies), groupAABB(resolved.bodies))
          : centerDist
        const tol = cappedTol(dSpec.tol, Math.max(0.45, want * 0.16))
        const ok = Math.abs(centerDist - want) <= tol || Math.abs(edgeDist - want) <= tol
        if (!ok) {
          reasons.push(`measured distance ${centerDist.toFixed(2)} m (expected ${want.toFixed(2)} m)`)
        } else {
          notes.push(`${centerDist.toFixed(1)} m away`)
          verifiedHere.push({ kind: 'length_m', value: want })
        }
      }
    }
  }

  // 5. Measure claim.angle (slope angle for Ramp or rotation angle for tilted bodies)
  if (claim.angle !== undefined) {
    const aSpec = typeof claim.angle === 'number' ? { value: claim.angle } : claim.angle
    const want = Number(aSpec.value)
    const tol = cappedTol(aSpec.tol, 5)
    if (phraseAngles.length && !phraseAngles.some(pa => Math.abs(pa.value - want) <= 2)) {
      reasons.push(`angle ${want}° contradicts phrase (${phraseAngles.map(pa => pa.raw).join(', ')})`)
    }
    if (!resolved.bodies.length) {
      reasons.push('no part to measure angle')
    } else {
      const measured = resolved.bodies.map(b => {
        if (b.kind === 'Ramp') return Math.atan2(b.size[1], b.size[0]) * 180 / Math.PI
        return Math.max(Math.abs(b.rot?.[0] || 0), Math.abs(b.rot?.[1] || 0), Math.abs(b.rot?.[2] || 0))
      })
      const best = measured.reduce((a, b) => Math.abs(a - want) <= Math.abs(b - want) ? a : b)
      if (Math.abs(best - want) > tol) {
        reasons.push(`measured angle ${best.toFixed(1)}° (expected ${want}°)`)
      } else {
        notes.push(`${best.toFixed(0)}°`)
        verifiedHere.push({ kind: 'angle_deg', value: want })
      }
    }
  } else if (phraseAngles.length && !phraseAngles.every(pa => coveredByVerifiedSub('angle_deg', pa.value))) {
    reasons.push(`phrase states angle ${phraseAngles[0].raw}, but claim omits "angle"`)
  }

  // 6. Measure claim.mass
  if (claim.mass !== undefined) {
    const want = Number(claim.mass)
    const tol = Math.max(0.15, want * 0.15)
    if (phraseMasses.length && !phraseMasses.some(pm => Math.abs(pm.value - want) <= 0.1)) {
      reasons.push(`mass ${want} kg contradicts phrase`)
    }
    if (!resolved.bodies.length) reasons.push('no part to measure mass')
    else {
      const ok = resolved.bodies.some(b => Math.abs((b.mass ?? 1) - want) <= tol)
      if (!ok) reasons.push(`measured mass ${resolved.bodies[0].mass} kg (expected ${want} kg)`)
      else { notes.push(`${want} kg`); verifiedHere.push({ kind: 'mass_kg', value: want }) }
    }
  } else if (phraseMasses.length && !phraseMasses.every(pm => coveredByVerifiedSub('mass_kg', pm.value))) {
    reasons.push(`phrase states mass ${phraseMasses[0].raw}, but claim omits "mass"`)
  }

  // 7. Measure claim.gravity
  if (claim.gravity !== undefined) {
    const want = Number(claim.gravity)
    if (Math.abs((world.gravity ?? 9.81) - want) > 0.35) {
      reasons.push(`gravity is ${world.gravity} m/s² (expected ${want} m/s²)`)
    } else {
      notes.push(`gravity ${world.gravity} m/s²`)
    }
  }

  // 8. Measure claim.wind / claim.field
  if (claim.wind !== undefined || claim.field !== undefined) {
    const activeFields = (sys.fields || []).filter(f => f.enabled !== false && Math.hypot(...(f.acceleration || [0, 0, 0])) > 0.1)
    if (claim.wind === false || claim.field === false) {
      if (activeFields.length) reasons.push(`wind/field present (${activeFields.length}), expected none`)
      else notes.push('no wind')
    } else if (!activeFields.length) {
      reasons.push('no active wind/acceleration field in scene')
    } else {
      notes.push('wind field active')
    }
  }

  // 9. Measure claim.opening
  if (claim.opening !== undefined) {
    const opSpec = claim.opening
    let matched = []
    if (typeof opSpec === 'string') {
      matched = openings.filter(a => a.id === opSpec || a.name?.toLowerCase() === opSpec.toLowerCase() || a.kind === opSpec.toLowerCase())
    } else if (opSpec === true) {
      matched = resolved.openings.length ? resolved.openings : openings
    } else if (typeof opSpec === 'object') {
      const re = opSpec.kind ? new RegExp(opSpec.kind, 'i') : null
      matched = openings.filter(a => !re || re.test(a.kind || '') || re.test(a.name || ''))
    }
    const valid = matched.filter(a => a.valid !== false)
    if (!valid.length) reasons.push(`no valid opening found for ${JSON.stringify(opSpec)}`)
    else notes.push(`opening ${valid[0].name}`)
  }

  // 10. Measure claim.relation (reusing shared placements.js!)
  if (claim.relation) {
    const rel = String(claim.relation)
    const ofArr = Array.isArray(claim.of) ? claim.of : (claim.of != null ? [claim.of] : [])
    const rB = ofArr[0] != null ? resolveRef(ofArr[0], world, actor, openings, spec) : { bodies: [], openings: [], isFloor: false, missing: false }
    const rC = ofArr[1] != null ? resolveRef(ofArr[1], world, actor, openings, spec) : { bodies: [], openings: [], isFloor: false, missing: false }
    if (ofArr[0] != null && !rB.isFloor && rB.missing) {
      reasons.push(`relation target "${ofArr[0]}" not found in scene`)
    } else if (ofArr[1] != null && !rC.isFloor && rC.missing) {
      reasons.push(`relation target "${ofArr[1]}" not found in scene`)
    } else {
      const effRel = (rel === 'on' || rel === 'on_top_of') && rB.isFloor ? 'on_floor' : rel
      // For multi-part enclosures (e.g. `of: ["ring_1", "ring_2", ...]`) when relation is `inside`/`outside`/`on`/`across`, merge ALL `ofArr` into bList!
      let bBodies = rB.bodies, cBodies = rC.bodies
      let opB = rB.openings[0] || null, opC = rC.openings[0] || null
      if (ofArr.length >= 2 && !['between'].includes(effRel.toLowerCase())) {
        const merged = resolvePartsList(ofArr, world, actor, openings, spec)
        if (merged.missing.length) {
          reasons.push(`relation target(s) not found: ${merged.missing.join(', ')}`)
        } else {
          bBodies = merged.bodies
          opB = merged.openings[0] || null
          cBodies = []
          opC = null
        }
      }
      if (!reasons.length) {
        const res = evaluateRelation(effRel, resolved.bodies, bBodies, cBodies, {
          items, actor, openings, sys,
          mode: claim.mode || 'all',
          maxGap: cappedTol(claim.maxGap, 3.0),
          minLevels: claim.minLevels ?? 2,
          openingB: opB,
          openingC: opC,
        })
        if (!res.ok) reasons.push(res.detail)
        else notes.push(res.detail)
      }
    }
  }

  // If claim only named parts (no explicit count/relation/size/distance/angle/gravity/wind/opening), still note existence!
  if (!notes.length && !reasons.length) {
    if (resolved.bodies.length || resolved.openings.length) {
      notes.push(`${resolved.logicalCount || resolved.bodies.length || resolved.openings.length} found`)
    } else {
      reasons.push('claim verified nothing (specify parts, count, relation, size, distance, gravity, wind, or opening)')
    }
  }

  // One part claimed as "a table" must not be something else on screen, such as "Crate".
  let builtAs = null
  if (hasPartsField && !resolved.missing.length && resolved.bodies.length) {
    const said = wordsOf(phrase)
    const groupUse = (spec?.groups || []).filter(g => [].concat(claim.parts).some(r => String(r).split('.')[0] === g.id)).flatMap(g => [...wordsOf(g.id), ...wordsOf(g.use), ...wordsOf(g.name)])
    const seen = new Set([...resolved.bodies.flatMap(o => [...partWords(o)]), ...resolved.openings.flatMap(o => [...wordsOf(o.name), ...wordsOf(o.id), ...wordsOf(o.kind)]), ...groupUse])
    if (said.length && !said.some(w => [...seen].some(v => sameThing(w, v)))) {
      const shown = [...new Set(resolved.bodies.map(o => o.name))].slice(0, 3).join(', ')
      if (resolved.bodies.length === 1) reasons.push(`the part shown is "${shown}", which does not match these words`)
      else builtAs = `"${phrase}" was built from: ${shown}`
    }
  }

  const ok = reasons.length === 0
  return {
    builtAs,
    relation: claim.relation ? relationName(claim.relation) : null,
    partIds: [...resolved.bodies, ...(ofResolved?.bodies || [])].map(o => o.id),
    phrase,
    phraseLow: pLow,
    ok,
    spans,
    reasons,
    notes,
    verified: ok ? verifiedHere : [],
    summary: ok
      ? `${phrase}: yes, ${notes.join(', ')}`
      : `${phrase}: no — ${reasons.join('; ')}`,
  }
}

// Check for contradictions between the user's goal sentence and the compiled goal / goal_checks!
export function checkGoalContradictions(userGoal, builtGoal, compiledGoal, world) {
  const contradictions = []
  const uGoal = String(userGoal || '').trim()
  if (!uGoal) return contradictions

  // 1. Verbatim goal text check
  if (builtGoal && !goalsMatch(uGoal, builtGoal)) {
    contradictions.push(`Goal changed: you asked "${uGoal}", built scene used "${builtGoal}".`)
  }

  const rules = compiledGoal?.rules || []
  const items = world?.items || []
  if (!rules.length) return contradictions

  const uLow = uGoal.toLowerCase().replace(/[’']/g, "'")

  // 2. Avoid / do-not-touch contradiction:
  //    If the user's goal says "without touching/hitting <X>" or "not to touch/hit <X>" or "avoid <X>",
  //    flag any check that HITS/TOPPLEs/MOVEs <X> OR if no avoid check covers <X>!
  const avoidPhrases = []
  const avoidRes = [
    /\bwithout\s+(?:ever\s+)?(?:touching|hitting|contacting|knocking|striking|disturbing)\s+(?:the\s+|any\s+|a\s+)?([a-z][a-z0-9 -]{1,30}?)(?=\s+(?:and|or|then|while|before|after|within|by)\b|[.,;!?]|$)/gi,
    /\b(?:do\s+not|don't|never|not\s+to)\s+(?:touch|hit|contact|knock|strike|disturb)\s+(?:the\s+|any\s+|a\s+)?([a-z][a-z0-9 -]{1,30}?)(?=\s+(?:and|or|then|while|before|after|within|by)\b|[.,;!?]|$)/gi,
    /\b(?:avoid|avoiding|miss|stay\s+clear\s+of)\s+(?:hitting\s+|touching\s+)?(?:the\s+|any\s+|a\s+)?([a-z][a-z0-9 -]{1,30}?)(?=\s+(?:and|or|then|while|before|after|within|by)\b|[.,;!?]|$)/gi,
  ]
  for (const re of avoidRes) {
    let m
    while ((m = re.exec(uLow))) {
      const phrase = m[1].trim().replace(/^(?:any|all|the|a|an|other)\s+/, '')
      if (phrase && !/^(?:ground|floor|it)$/.test(phrase)) avoidPhrases.push(phrase)
    }
  }

  for (const ap of avoidPhrases) {
    const stems = ap.split(/\s+/).map(singularize).filter(w => w.length >= 3 && !CONNECTING_WORDS.has(w))
    if (!stems.length) continue
    const matchesBody = idx => {
      const o = items[idx]
      if (!o) return false
      const toks = [...normPhrase(o.name).split(/[^a-z]+/), ...normPhrase(o.id).split(/[^a-z]+/), (o.kind || '').toLowerCase()].map(singularize)
      return stems.some(st => toks.includes(st))
    }
    // Check if any rule requires HITTING/TOPPLE/MOVE on an avoided object!
    for (const r of rules) {
      if (['hit', 'hitAll', 'hitAny'].includes(r.kind)) {
        const hitIds = r.targets || (r.target != null ? [r.target] : [])
        const bad = hitIds.filter(matchesBody)
        if (bad.length) {
          contradictions.push(`Goal contradiction: sentence says not to touch "${ap}", but check requires hitting ${bad.map(i => items[i].name).join(', ')}.`)
        }
      }
    }
    // Check if matching objects exist in the scene, yet NO avoid/avoidAll/avoidAperture rule protects them!
    const matchingSceneIds = items.flatMap((o, i) => matchesBody(i) ? [i] : [])
    if (matchingSceneIds.length) {
      const protectedIds = new Set(rules.flatMap(r =>
        r.kind === 'avoid' ? [r.target] :
        r.kind === 'avoidAll' ? (r.targets || []) : []))
      const hasAvoidAp = rules.some(r => r.kind === 'avoidAperture')
      const anyProtected = matchingSceneIds.some(i => protectedIds.has(i)) || hasAvoidAp
      if (!anyProtected) {
        contradictions.push(`Goal contradiction: sentence says not to touch "${ap}", but no avoid check covers ${matchingSceneIds.map(i => items[i].name).slice(0, 3).join(', ')}.`)
      }
    }
  }

  // 3. Goal count / mode contradiction (e.g. "exactly 2 cups" vs check with count 1 or mode 'at_least')
  const countRules = rules.filter(r => ['topple', 'move', 'offSupport', 'onSurface'].includes(r.kind) && (r.targets?.length > 1 || r.subjects?.length > 1 || r.count != null))
  if (countRules.length) {
    const numWordPat = '(?:\\d+|zero|one|two|both|three|four|five|six|seven|eight|nine|ten|eleven|twelve)'
    const exM = uLow.match(new RegExp(`\\b(exactly|at least|at most)\\s+(${numWordPat})\\b`))
    if (exM) {
      const wantMode = exM[1] === 'exactly' ? 'exact' : exM[1] === 'at most' ? 'at_most' : 'at_least'
      const wantN = /^\d+$/.test(exM[2]) ? Number(exM[2]) : NUM_WORDS[exM[2]]
      const matched = countRules.some(r => (r.mode || 'at_least') === wantMode && r.count === wantN)
      if (!matched) {
        const got = countRules.map(r => `${r.mode || 'at_least'} ${r.count}`).join(', ')
        contradictions.push(`Goal contradiction: sentence asks for "${exM[1]} ${wantN}", but goal_checks checks "${got}".`)
      }
    } else if (/\bboth\b/.test(uLow)) {
      const matched = countRules.some(r => r.count === 2)
      if (!matched) {
        const got = countRules.map(r => `${r.mode || 'at_least'} ${r.count}`).join(', ')
        contradictions.push(`Goal contradiction: sentence asks for "both" (2), but goal_checks checks "${got}".`)
      }
    } else {
      const bareM = uLow.match(new RegExp(`\\b(?:knock|topple|move|push|drop|slide)(?:\\s+(?:over|down|off))?\\s+(${numWordPat})\\s+[a-z]+`))
      if (bareM) {
        const wantN = /^\d+$/.test(bareM[1]) ? Number(bareM[1]) : NUM_WORDS[bareM[1]]
        if (Number.isFinite(wantN) && !countRules.some(r => r.count === wantN)) {
          const got = countRules.map(r => `${r.mode || 'at_least'} ${r.count}`).join(', ')
          contradictions.push(`Goal contradiction: sentence asks for ${wantN}, but goal_checks checks "${got}".`)
        }
      }
    }
  }

  // 4. The check must look at the thing the goal names, and test what the verb asks for.
  const avoided = new Set(avoidPhrases.flatMap(wordsOf))
  const asked = wordsOf(uLow).filter(w => !avoided.has(w))
  const nameWords = items.map(o => new Set(wordsOf(o.name)))
  const actorIdx = compiledGoal?.actor
  const named = items.flatMap((_, i) => i !== actorIdx && asked.some(w => nameWords[i].has(w)) ? [i] : [])
  const act = rules.filter(r => !/^avoid/.test(r.kind))
  const refs = new Set(act.flatMap(r => [r.target, r.subject, r.support, r.via, r.after, r.a, r.b, r.boundTarget, r.surface, ...(r.targets || []), ...(r.subjects || []), ...(r.boundTargets || [])]).filter(Number.isInteger))
  const byPlace = act.some(r => ['travel', 'rise', 'crossGap', 'inside', 'through'].includes(r.kind))
  const has = (...k) => act.some(r => k.includes(r.kind))
  const verb = [
    [/\b(?:knock|tip|push)(?:s|ed|ing)?\b[^.]*?\bover\b|\btopple/, 'fall over', ['topple']],
    [/\b(?:knock|push|get|slide)(?:s|ed|ing)?\b[^.]*?\boff\s+(?:of\s+)?(?:the|a|an|its)\b/, 'come off its support', ['offSupport']],
    [/^(?:hit|strike)\b/, 'be hit', ['hit', 'hitAny', 'hitAll', 'afterEvent']],
  ].find(([re]) => re.test(uLow))
  if (act.length && verb && !has(...verb[2])) {
    contradictions.push(`Goal contradiction: something must ${verb[1]}, but the check only tests "${[...new Set(act.map(r => r.kind))].join(', ')}".`)
  } else if (act.length && named.length && !byPlace && !named.some(i => refs.has(i))) {
    contradictions.push(`Goal contradiction: your goal names ${[...new Set(named.map(i => items[i].name))].slice(0, 3).join(', ')}, but no check looks at it.`)
  }

  return contradictions
}

// Main entry point: verify `spec.claims` + sentence coverage + goal contradictions.
export function verifyClaims(userPrompt, buildResult, spec, compiledGoal = null) {
  const fullPrompt = String(userPrompt || '').trim()
  const { sceneText, goalText } = splitPromptSentences(fullPrompt)
  const world = buildResult.world
  const actor = world?.items?.[buildResult.actor] || null
  const openings = world?.context?.extensions?.apertures || []

  const goalContradictions = checkGoalContradictions(goalText, buildResult.goal, compiledGoal, world)

  // Tokenize sceneText with character offsets for on-screen highlighting
  const tokenRe = /[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*/g
  const rawTokens = []
  let tm
  while ((tm = tokenRe.exec(sceneText))) {
    rawTokens.push({ text: tm[0], start: tm.index, end: tm.index + tm[0].length })
  }

  const rawClaims = Array.isArray(spec?.claims) ? spec.claims : []
  if (!rawClaims.length) {
    const sentenceTokens = rawTokens.map(t => {
      const low = t.text.toLowerCase()
      const isNum = /^\d+(?:\.\d+)?$/.test(low) || Object.hasOwn(NUM_WORDS, low)
      const isConn = CONNECTING_WORDS.has(low)
      return { ...t, covered: false, isNumber: isNum, needsCover: !isConn }
    })
    return {
      mode: 'unchecked_no_claims',
      hasClaims: false,
      passed: false,
      hasUnbuilt: true,
      summary: 'This answer was not checked against your sentence',
      banner: 'This answer was not checked against your sentence',
      sceneText,
      goalText,
      claims: [],
      sentenceTokens,
      uncoveredWords: sentenceTokens.filter(t => t.needsCover).map(t => t.text),
      uncoveredNumbers: sentenceTokens.filter(t => t.isNumber).map(t => t.text),
      goalContradictions,
    }
  }

  // 2-pass evaluation: Pass 1 verifies atomic claims; Pass 2 lets compound relation claims
  // rely on strictly-shorter already-verified sub-claims (never letting an unverified number pass!).
  const pass1 = rawClaims.map(c => evaluateSingleClaim(c, fullPrompt, world, actor, openings, spec, []))
  const verifiedSubs = pass1.filter(c => c.ok && c.verified?.length)
  const evaluated = rawClaims.map((c, idx) =>
    pass1[idx].ok ? pass1[idx] : evaluateSingleClaim(c, fullPrompt, world, actor, openings, spec, verifiedSubs))
  // A placement word only counts as covered when some true claim measured that placement.
  const proven = evaluated.filter(c => c.ok && c.relation)
  for (const c of evaluated) {
    if (!c.ok) continue
    const low = normPhrase(c.phrase)
    for (const [re, word, allowed] of PLACEMENT_WORDS) {
      if (!re.test(low)) continue
      if (proven.some(q => allowed.includes(q.relation) && (q === c || re.test(normPhrase(q.phrase))))) continue
      c.ok = false
      c.verified = []
      c.reasons.push(`"${word}" was never measured (add a "relation")`)
      c.summary = `${c.phrase}: no — ${c.reasons.join('; ')}`
    }
  }
  const failedClaims = evaluated.filter(c => !c.ok)

  // Things the user should see even though they do not make the answer wrong.
  const remarks = evaluated.flatMap(c => c.ok && c.builtAs ? [c.builtAs] : [])
  const claimedIds = new Set(evaluated.flatMap(c => c.partIds || []))
  const extra = (world?.items || []).filter(o => o !== actor && !claimedIds.has(o.id))
  if (extra.length) {
    const names = [...new Set(extra.map(o => o.name))]
    remarks.push(`Also in the scene, but not tied to your sentence: ${names.slice(0, 6).join(', ')}${names.length > 6 ? ` and ${names.length - 6} more` : ''}`)
  }

  // Compute character-level coverage on `sceneText` from TRUE claims only!
  const coveredMask = new Uint8Array(sceneText.length)
  for (const c of evaluated) {
    if (!c.ok) continue
    const sceneSpans = findPhraseSpans(sceneText, c.phrase)
    for (const [a, b] of sceneSpans) {
      for (let i = Math.max(0, a); i < Math.min(sceneText.length, b); i++) coveredMask[i] = 1
    }
  }

  const sentenceTokens = rawTokens.map(t => {
    let covCount = 0
    for (let i = t.start; i < t.end; i++) if (coveredMask[i]) covCount++
    const covered = covCount >= Math.ceil((t.end - t.start) * 0.6)
    const low = t.text.toLowerCase()
    const isNum = /^\d+(?:\.\d+)?$/.test(low) || Object.hasOwn(NUM_WORDS, low)
    const isConn = CONNECTING_WORDS.has(low)
    return { ...t, covered, isNumber: isNum, needsCover: !isConn }
  })

  const uncoveredNumbers = sentenceTokens.filter(t => t.isNumber && !t.covered).map(t => t.text)
  const uncoveredWords = sentenceTokens.filter(t => t.needsCover && !t.covered && !t.isNumber).map(t => t.text)

  const passed = failedClaims.length === 0 && uncoveredNumbers.length === 0 && uncoveredWords.length === 0 && goalContradictions.length === 0
  const yesCount = evaluated.filter(c => c.ok).length
  const noCount = failedClaims.length + goalContradictions.length + (uncoveredNumbers.length ? 1 : 0) + (uncoveredWords.length ? 1 : 0)

  return {
    mode: 'claims_checked',
    hasClaims: true,
    passed,
    hasUnbuilt: !passed,
    summary: passed
      ? `${yesCount} of ${evaluated.length} claims verified · sentence covered`
      : `${yesCount} yes, ${noCount} issue${noCount === 1 ? '' : 's'} found`,
    banner: null,
    sceneText,
    goalText,
    claims: evaluated,
    sentenceTokens,
    uncoveredWords,
    uncoveredNumbers,
    goalContradictions,
    remarks,
  }
}

// Render the user's sentence with uncovered content words/numbers underlined.
export function renderHighlightedSentenceHtml(claimReport, escapeFn) {
  if (!claimReport || !claimReport.sceneText) return ''
  const text = claimReport.sceneText
  const tokens = claimReport.sentenceTokens || []
  let out = '', cursor = 0
  for (const t of tokens) {
    if (t.start > cursor) out += escapeFn(text.slice(cursor, t.start))
    if (!t.covered && t.needsCover) {
      const tip = t.isNumber ? 'Number not covered by a verified claim' : 'Word not covered by a verified claim'
      out += '<u class="uncovWord' + (t.isNumber ? ' num' : '') + '" title="' + tip + '">' + escapeFn(t.text) + '</u>'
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
