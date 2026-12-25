// Honest prompt-to-world coverage report.
// Compares a compiled world against a user's sentence (typed directly or kept on screen
// when pasting an AI assistant's JSON answer).
// Statuses:
//   - "built"          (present and matching in the compiled world)
//   - "assumed"        (default or unstated dimension declared in assumptions)
//   - "not_understood" (requested in text, missing/altered/undeclared-extra — blocks auto search)
//   - "unchecked"      (standalone JSON with no user description — NEVER shown green)

const NUM_WORDS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6,
  seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12,
}

const GOAL_LEAD_RE = /^(?:hit|strike|knock|topple|move|push|displace|avoid|travel|fly|rise|jump|finish|end|land|stop|come|score|throw|shoot|fire|launch|send|roll|get|make|putt|drop|slide|swing|reach|go|pass)\b/i

// A later sentence that only describes the scene: "Behind the gate is a crate", "The gap is 20 inches wide".
const ORDER_RE = /^(?:please|now|then|first|next,|finally|hit|strike|knock|topple|tip|move|push|pull|shove|displace|avoid|travel|fly|rise|jump|finish|end|land|stop|come|score|throw|shoot|fire|launch|send|roll|get|make|putt|drop|slide|swing|reach|go|pass|press|touch|snap|break|cut|use|bounce|keep|leave|put|let|cross|clear|trigger|activate|open|release|sink|float|kick|bowl|ring|tap|smash|bump|bring|guide|aim|clip|miss|stay|steer|dunk|lob|nudge|scatter|set|stand|don['’]t|do|never|only|find|see|show|what|how|which|can|could|would|is it|are there)\b/i
const WISH_RE = /\b(?:must|should|needs? to|has to|have to|ought|want|wants|would like|goal|aim is|try|make sure|so that|without|never|don['’]t|do not|i|you|your|can|win)\b/i
const VERB_RE = /\b(?:is|are|was|has|have|stands?|sits?|lies|lie|rests?|hangs?|floats?|leans?|waits?|runs?|slides?|swings?|moves?|patrols?|rides?|falls?|waits?|stops|ends|drifts?|flows?|blows?|weighs?|measures?|opens?|holds?|snaps?|breaks?|pushes|pulls|attracts?|repels?|spins?|connects|joins|leads?|slopes?|surrounds?|blocks?|separates?|rolls?|bounces|throws|starts?|carries|faces|there(?:['’]s)?|picture|imagine)\b/i
const ASK_RE = /,\s*(?:then\s+|now\s+)?(?:hit|strike|knock|topple|push|press|avoid|land|score|throw|shoot|fire|launch|send|touch|snap|get|make|use)\b/i
export const describesScene = s => !ORDER_RE.test(s) && !WISH_RE.test(s) && VERB_RE.test(s) && !ASK_RE.test(s)

export function splitPromptSentences(raw) {
  const trimmed = String(raw || '').trim()
  if (!trimmed || trimmed.startsWith('{') || /^```/.test(trimmed)) {
    return { sceneText: '', goalText: '', isJson: true }
  }
  const parts = trimmed.replace(/(?:[.!?,]\s*|\s+)(?:thank you|thanks|cheers|please and thank you|ta)(?:\s+(?:very much|so much|a lot|in advance))?[\s.!]*$/i, '').replace(/[.?!]+$/, '').split(/(?:[.!?]\s+|\n+|\s*;\s*|\s+goal:\s*)/i).map(s => s.trim()).filter(Boolean)
  if (parts.length === 1) {
    // "A ball and a crate, hit the crate" has its goal after a comma.
    const comma = /,\s*(?:and\s+|then\s+|now\s+)?(?=(?:hit|strike|knock|topple|move|push|avoid|finish|land|stop|score|throw|shoot|fire|launch|send|roll|get|make|drop|slide|swing|reach|jump)\s+(?:the|a|an|all|every|both|each|over|down|at|it|them|exactly|inside|on|near|within|before)\b)/i.exec(parts[0])
    if (comma) return { sceneText: parts[0].slice(0, comma.index).trim(), goalText: parts[0].slice(comma.index + comma[0].length).trim(), isJson: false }
    return { sceneText: parts[0], goalText: '', isJson: false }
  }
  // Support reversed order: "Fire the ball at the target. A ball and a target 5 m away."
  if (parts.length === 2 && GOAL_LEAD_RE.test(parts[0]) && /^(?:a|an|the|two|three|four|five|\d+|low|moon|mars|lunar|in|on)\b/i.test(parts[1])) {
    return { sceneText: parts[1], goalText: parts[0], isJson: false, reversed: true }
  }
  const scene = [], goal = []
  parts.forEach((s, i) => (i === 0 || describesScene(s) ? scene : goal).push(s))
  return { sceneText: scene.join('. '), goalText: goal.join('. ').trim(), isJson: false }
}

function normStr(s) {
  return String(s || '')
    .toLowerCase()
    .replace(/\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/g, w => String(NUM_WORDS[w]))
    .replace(/(\d)\s*met(?:er|re)s?\b/g, '$1 m')
    .replace(/(\d)\s*centimet(?:er|re)s?\b/g, '$1 cm')
    .replace(/[.?!]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

export function goalsMatch(userGoal, builtGoal) {
  const bare = text => normStr(text).replace(/\b(?:the|an?)\s+/g, '').replace(/[’]/g, "'")
  const u = bare(userGoal)
  const b = bare(builtGoal)
  if (!u) return true
  if (!b) return false
  return u === b
}

function singularize(w) {
  if (w.endsWith('boxes')) return w.slice(0, -2)
  if (w.endsWith('dominoes')) return 'domino'
  if (w.endsWith('ies') && w.length > 4) return w.slice(0, -3) + 'y'
  if (w.endsWith('es') && /(?:ch|sh|x|z|s)es$/.test(w)) return w.slice(0, -2)
  if (w.endsWith('s') && !w.endsWith('ss') && w.length > 3) return w.slice(0, -1)
  return w
}

// Known physical noun patterns checked with counts/kinds/openings
const CNT = '(?:(\\d+)(?!\\s*(?:cm|m|kg|s|sec)\\b)\\s+)?'
const CHECKABLE_NOUNS = [
  { key: 'ball', re: new RegExp(`\\b${CNT}(?:(?:red|orange|yellow|green|teal|blue|purple|pink|black|gray|white|heavy|light|bouncy|slippery|small|large|gold)\\s+){0,2}(?:balls?|spheres?|marbles?|basketballs?|footballs?|baseballs?|pinballs?|pucks?)\\b`, 'gi'), match: o => o.kind === 'Ball' || /\b(?:ball|marble|puck)\b/i.test(o.name) },
  { key: 'target', re: new RegExp(`\\b${CNT}(?:(?:red|orange|yellow|green|teal|blue|purple|pink|black|gray|white|small|large|gold)\\s+){0,2}targets?\\b`, 'gi'), match: o => /\btarget\b/i.test(o.name) },
  { key: 'wall', re: new RegExp(`\\b${CNT}(?:(?:tall|low|high|thin|thick|moving|sliding|concrete|fixed|static)\\s+){0,2}(?:walls?|barriers?|fences?)\\b`, 'gi'), match: o => /\b(?:wall|barrier|fence)\b/i.test(o.name) },
  { key: 'domino', re: new RegExp(`\\b${CNT}(?:(?:teal|red|blue|yellow|thin|tall)\\s+){0,2}domino(?:es|s)?\\b`, 'gi'), match: o => o.kind === 'Domino' || /\bdomino\b/i.test(o.name) },
  { key: 'pin', re: new RegExp(`\\b${CNT}(?:(?:white|bowling|domino)\\s+){0,2}pins?\\b`, 'gi'), match: o => /\bpin\b/i.test(o.name) },
  { key: 'box', re: new RegExp(`\\b${CNT}(?:(?:red|orange|yellow|green|teal|blue|purple|pink|heavy|small|large|wooden)\\s+){0,2}(?:box(?:es)?|blocks?|cubes?|crates?)\\b`, 'gi'), match: o => o.kind === 'Box' && (o.dynamic || /\b(?:box|block|cube|crate)\b/i.test(o.name)) },
  { key: 'ramp', re: new RegExp(`\\b${CNT}(?:(?:yellow|steep|long|short)\\s+){0,2}ramps?\\b`, 'gi'), match: o => o.kind === 'Ramp' || /\bramp\b/i.test(o.name) },
  { key: 'cylinder', re: new RegExp(`\\b${CNT}(?:(?:orange|red|blue|tall|round)\\s+){0,2}(?:cylinders?|pillars?|barrels?|bottles?|cans?)\\b`, 'gi'), match: o => o.kind === 'Cylinder' || /\b(?:cylinder|pillar|barrel|bottle|can)\b/i.test(o.name) },
  { key: 'cone', re: new RegExp(`\\b${CNT}(?:(?:orange|red|blue)\\s+){0,2}cones?\\b`, 'gi'), match: o => o.kind === 'Cone' || /\bcone\b/i.test(o.name) },
  { key: 'pendulum', re: new RegExp(`\\b${CNT}(?:swinging\\s+|hanging\\s+)?pendulums?\\b`, 'gi'), match: (o, w) => /\bpendulum\b/i.test(o.name) || (w.systems?.joints?.length || 0) > 0 },
  { key: 'seesaw', re: /\bseesaws?\b/gi, match: (o, w) => /\bseesaw|beam\b/i.test(o.name) && (w.systems?.joints?.length || 0) > 0 },
  { key: 'windmill', re: /\bwindmills?\b/gi, match: (o, w) => /\bblade|windmill\b/i.test(o.name) && (w.systems?.joints?.length || 0) > 0 },
  { key: 'goalkeeper', re: new RegExp(`\\b${CNT}(?:moving\\s+)?(?:goalkeepers?|goalies?|defenders?)\\b`, 'gi'), match: o => /\b(?:goalkeeper|goalie|keeper|defender)\b/i.test(o.name) },
  { key: 'doorway', re: /\bdoorways?\b/gi, match: (_o, w) => (w.context?.extensions?.apertures || []).some(a => a.kind === 'doorway') },
  { key: 'hoop', re: /\b(?:basketball\s+)?(?:hoops?|rims?)\b/gi, match: (_o, w) => (w.context?.extensions?.apertures || []).some(a => a.kind === 'hoop') },
  { key: 'pocket', re: /\b(?:corner\s+)?pockets?\b/gi, match: (_o, w) => (w.context?.extensions?.apertures || []).some(a => a.kind === 'pocket') },
  { key: 'tunnel', re: /\btunnels?\b/gi, match: (_o, w) => (w.context?.extensions?.apertures || []).some(a => a.kind === 'tunnel') },
]

// Non-noun words excluded when scanning for arbitrary unchecked nouns in a user sentence
const STOPWORDS = new Set([
  'a', 'an', 'the', 'and', 'or', 'but', 'with', 'without', 'no', 'not', 'of', 'in', 'on', 'at', 'to', 'from', 'by', 'for',
  'into', 'onto', 'over', 'under', 'above', 'below', 'between', 'behind', 'beside', 'near', 'next', 'across', 'around',
  'through', 'against', 'off', 'up', 'down', 'out', 'away', 'ahead', 'apart', 'beyond', 'after', 'before', 'left', 'right',
  'top', 'bottom', 'middle', 'center', 'centre', 'edge', 'end', 'side', 'front', 'back', 'far', 'other', 'each', 'both',
  'all', 'any', 'some', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
  'first', 'second', 'third', 'last', 'same', 'another', 'them', 'it', 'its', 'there', 'here', 'this', 'that', 'these',
  'build', 'make', 'create', 'place', 'add', 'put', 'set', 'world', 'scene', 'setup', 'seed', 'gravity', 'moon', 'lunar',
  'mars', 'earth', 'low', 'high', 'tall', 'short', 'long', 'wide', 'narrow', 'thin', 'thick', 'big', 'small', 'large',
  'heavy', 'light', 'bouncy', 'slippery', 'icy', 'windy', 'fixed', 'static', 'dynamic', 'wooden', 'concrete', 'metal',
  'red', 'orange', 'yellow', 'green', 'teal', 'blue', 'purple', 'pink', 'black', 'gray', 'grey', 'white', 'gold',
  'moving', 'sliding', 'swinging', 'hanging', 'spinning', 'rolling', 'leaning', 'balanced', 'tilted', 'stacked',
  'sleeping', 'missing', 'facing', 'joined', 'connected', 'approaching', 'spaced', 'offset', 'row', 'line', 'stack',
  'tower', 'ring', 'grid', 'pair', 'group', 'm', 'cm', 'kg', 's', 'sec', 'seconds', 'meter', 'meters', 'metre', 'metres',
  'centimeter', 'centimeters', 'centimetre', 'centimetres', 'hilly', 'curved', 'straight', 'flat', 'open', 'shaped',
  'rigid', 'floor', 'ground', 'room', 'rooms', 'corridor', 'maze', 'terrain', 'hill', 'hills', 'valley', 'road', 'bridge',
  'lane', 'pitch', 'course', 'table', 'board', 'section', 'seat', 'corner', 'hinged', 'patrolling', 'patrol', 'crosswind',
  'updraft', 'boost', 'pad', 'zone', 'wind', 'baffle', 'baffles', 'obstacle', 'obstacles', 'object', 'objects', 'body', 'bodies',
])

const STRUCTURAL_NAME_RE = /\b(?:floor|ground|deck|wall|rail|cushion|frame|post|leg|beam|pivot|stand|base|roof|side|berm|terrain|slope|pad|lane|pitch|road|table|bed|playfield|threshold|support|rest|stop|ledge|shelf|gantry|backboard|net|rim|bar|crossbar|arch|tunnel|bridge|ramp|step|stair|room)\b/i

function worldTokens(world) {
  const toks = new Set()
  for (const o of world?.items || []) {
    if (o.kind) toks.add(singularize(o.kind.toLowerCase()))
    for (const w of normStr(o.name).split(/[^a-z]+/)) {
      if (w.length >= 2) toks.add(singularize(w))
    }
  }
  for (const a of world?.context?.extensions?.apertures || []) {
    if (a.kind) toks.add(singularize(a.kind.toLowerCase()))
    for (const w of normStr(a.name).split(/[^a-z]+/)) {
      if (w.length >= 2) toks.add(singularize(w))
    }
  }
  if ((world?.systems?.joints?.length || 0) > 0) {
    toks.add('joint'); toks.add('hinge'); toks.add('pendulum'); toks.add('seesaw'); toks.add('windmill'); toks.add('gate')
  }
  if ((world?.systems?.fields?.length || 0) > 0) {
    toks.add('wind'); toks.add('crosswind'); toks.add('updraft'); toks.add('boost'); toks.add('field')
  }
  if ((world?.systems?.agents?.length || 0) > 0) {
    toks.add('mover'); toks.add('patrol')
  }
  return toks
}

export function buildCoverageReport(rawPrompt, {
  world,
  actor,
  goal,
  defaults = [],
  assumptions = [],
  suggested = false,
  lines = [],
  comparedWithPrompt = true,
  isPastedJson = false,
} = {}) {
  const items = []
  const { sceneText, goalText, isJson } = splitPromptSentences(rawPrompt)
  const worldItems = world?.items || []

  // Standalone JSON with NO user description -> NEVER show green or "0 not understood"!
  if (isJson || !sceneText || !comparedWithPrompt) {
    items.push({
      text: 'Not compared with a description',
      kind: 'info',
      status: 'unchecked',
      detail: 'Standalone JSON loaded with no typed description to verify against.',
    })
    for (const a of [...defaults, ...assumptions]) {
      items.push({ text: a, kind: 'object', status: 'assumed', detail: 'Declared in scene spec' })
    }
    if (goal) {
      items.push({
        text: `Goal: "${goal}"`,
        kind: 'goal',
        status: 'unchecked',
        detail: lines.join(' · ') || 'No user sentence to compare goal against',
      })
    }
    return {
      items,
      comparedWithPrompt: false,
      hasUnbuilt: false,
      goalChanged: false,
      userGoal: '',
      builtGoal: goal || '',
      summary: 'Not compared with a description',
    }
  }

  const sNorm = normStr(sceneText)
  const wToks = worldTokens(world)

  // 1. Check explicit negations ("no goalkeeper", "without wind", "no baffles")
  const negatedWords = new Set()
  for (const m of sNorm.matchAll(/\b(?:no|without(?:\s+a|\s+any)?)\s+([a-z][a-z-]{2,})\b/g)) {
    const what = singularize(m[1])
    negatedWords.add(what)
    let present = false
    if (/^(?:goalkeeper|goalie|defender)/.test(what)) {
      present = worldItems.some(o => /\b(?:goalkeeper|goalie|keeper|defender)\b/i.test(o.name))
    } else if (/wind|crosswind/.test(what)) {
      present = (world?.systems?.fields || []).some(f => f.enabled !== false)
    } else {
      present = worldItems.some(o => normStr(o.name).split(/[^a-z]+/).some(t => singularize(t) === what))
    }
    items.push({
      text: m[0],
      kind: 'relation',
      status: present ? 'not_understood' : 'built',
      detail: present ? `Excluded "${m[1]}" is still present in the built scene` : 'Verified absent',
    })
  }

  // 2. Check explicit gravity modifier
  if (/\b(?:moon|lunar)\b/.test(sNorm)) {
    const ok = Math.abs((world?.gravity ?? 9.81) - 1.62) < 0.35
    items.push({ text: 'Moon gravity', kind: 'physics', status: ok ? 'built' : 'not_understood', detail: `${world?.gravity} m/s²` })
  } else if (/\bmars\b/.test(sNorm)) {
    const ok = Math.abs((world?.gravity ?? 9.81) - 3.71) < 0.35
    items.push({ text: 'Mars gravity', kind: 'physics', status: ok ? 'built' : 'not_understood', detail: `${world?.gravity} m/s²` })
  }

  // 3. Check requested known nouns & counts (skip negated spans)
  const negSpanRe = /\b(?:no|without(?:\s+a|\s+any)?)\s+[a-z0-9\s-]+?(?=,|\band\b|$)/g
  const positiveText = sNorm.replace(negSpanRe, '')
  const seenKeys = new Set()
  const checkedTokens = new Set()
  for (const spec of CHECKABLE_NOUNS) {
    spec.re.lastIndex = 0
    let match
    while ((match = spec.re.exec(positiveText))) {
      if (seenKeys.has(spec.key)) break
      seenKeys.add(spec.key)
      for (const w of match[0].toLowerCase().split(/[^a-z]+/)) {
        if (w.length >= 2) checkedTokens.add(singularize(w))
      }
      const reqCount = match[1] ? Number(match[1]) : 1
      const found = worldItems.filter(o => spec.match(o, world)).length
      const hasAperture = ['doorway', 'hoop', 'pocket', 'tunnel'].includes(spec.key) && spec.match(null, world)
      const ok = hasAperture || found >= reqCount
      items.push({
        text: match[0].trim(),
        kind: match[1] ? 'count' : 'object',
        status: ok ? 'built' : 'not_understood',
        detail: hasAperture ? 'Opening present' : `Found ${found}${reqCount > 1 ? ` / ${reqCount}` : ''}`,
      })
    }
  }

  // 4. Check ALL OTHER content nouns in the sentence (never silently drop unknown nouns like "giraffe", "cat", "bucket", "chair"!)
  const seenUnknown = new Set()
  for (const rawTok of positiveText.split(/[^a-z]+/)) {
    if (rawTok.length < 3) continue
    const tok = singularize(rawTok)
    if (STOPWORDS.has(rawTok) || STOPWORDS.has(tok) || checkedTokens.has(tok) || negatedWords.has(tok) || seenUnknown.has(tok)) continue
    seenUnknown.add(tok)
    const inWorld = wToks.has(tok)
    items.push({
      text: rawTok,
      kind: 'object',
      status: inWorld ? 'built' : 'not_understood',
      detail: inWorld ? `Matched "${tok}" in scene` : `Not found in built scene — no part or opening matches "${rawTok}"`,
    })
  }

  // 5. Check explicit height ("2 m tall wall" / "wall 2 m tall")
  for (const m of positiveText.matchAll(/\b(\d*\.?\d+)\s*(cm|m)\s+(?:tall|high)\b/g)) {
    const wantM = Number(m[1]) / (m[2] === 'cm' ? 100 : 1)
    const ok = worldItems.some(o => Math.abs((o.size?.[1] || 0) - wantM) <= Math.max(0.2, wantM * 0.12))
    items.push({
      text: m[0],
      kind: 'size',
      status: ok ? 'built' : 'not_understood',
      detail: ok ? `Matched ${wantM} m height` : `No body has height near ${wantM} m`,
    })
  }

  // 6. When checking pasted JSON against a user sentence, flag undeclared added parts not mentioned in the sentence or assumptions!
  if (isPastedJson) {
    const promptToks = new Set(normStr(sceneText + ' ' + goalText + ' ' + assumptions.join(' ') + ' ' + defaults.join(' ')).split(/[^a-z]+/).map(singularize))
    const extraNames = []
    for (const o of worldItems) {
      if (!o.dynamic && STRUCTURAL_NAME_RE.test(o.name || '')) continue
      const oToks = normStr(o.name).split(/[^a-z]+/).map(singularize).filter(t => t.length >= 3 && !STOPWORDS.has(t))
      const kindTok = singularize((o.kind || '').toLowerCase())
      const mentioned = oToks.some(t => promptToks.has(t)) || promptToks.has(kindTok)
      if (!mentioned && !extraNames.includes(o.name)) extraNames.push(o.name)
    }
    for (const nm of extraNames.slice(0, 6)) {
      items.push({
        text: `Added part: ${nm}`,
        kind: 'object',
        status: 'not_understood',
        detail: `"${nm}" was added by the JSON but not mentioned in your sentence or assumptions`,
      })
    }
  }

  // 7. Record declared defaults & assumptions explicitly
  const dedupAssumed = new Set()
  for (const a of [...defaults, ...assumptions]) {
    if (!a || dedupAssumed.has(a)) continue
    dedupAssumed.add(a)
    items.push({ text: a, kind: 'object', status: 'assumed', detail: 'Default / assumption' })
  }

  // 8. Check the goal sentence verbatim!
  let goalChanged = false
  if (goalText) {
    const exact = goalsMatch(goalText, goal)
    goalChanged = !exact
    items.push({
      text: `Goal: "${goalText}"`,
      kind: 'goal',
      status: exact ? 'built' : 'not_understood',
      detail: exact ? (lines.join(' · ') || 'User goal kept verbatim') : `Goal changed: you asked "${goalText}", built scene used "${goal}"`,
    })
  } else if (goal) {
    items.push({
      text: `Suggested goal: "${goal}"`,
      kind: 'goal',
      status: 'assumed',
      detail: 'No goal sentence given; suggested automatically',
    })
  }

  const builtCount = items.filter(x => x.status === 'built').length
  const assumedCount = items.filter(x => x.status === 'assumed').length
  const unbuiltCount = items.filter(x => x.status === 'not_understood').length

  return {
    items,
    comparedWithPrompt: true,
    hasUnbuilt: unbuiltCount > 0,
    goalChanged,
    userGoal: goalText,
    builtGoal: goal || '',
    summary: `${builtCount} built, ${assumedCount} assumed, ${unbuiltCount} not understood`,
  }
}
