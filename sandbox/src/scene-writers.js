// Replaceable text-to-scene writers sharing one uniform contract:
//   writer.generate(prompt, opts) -> Promise<{ ok, refused, reason?, spec?, world?, actor?, goal?, lines?, seconds?, expectMotionIds?, assumptions, repairs? }>
//
// Four writers implement this interface:
//   1. legacyGrammarWriter  — pre-Commit-3 baseline (procedural presets + classic sentence grammar)
//   2. localSceneWriter     — upgraded rule-based writer emitting `afterimage-scene` v1 JSON with explicit assumptions & physics refusals
//   3. jsonSceneWriter      — pasted `afterimage-scene` v1 JSON compiler for external assistants/users
//   4. localModelWriter     — pluggable schema-constrained local LLM JSON writer with up to 3 compiler-error repair rounds (no model bundled/downloaded)

import { compileScene, runSettleTest, SCENE_FORMAT, SCENE_VERSION } from './scene-ir.js'
import { preflightRapier } from './preflight.js'
import { HANDWRITTEN_SCENES } from './scene-examples-15.js'
import { splitPromptSentences, goalsMatch } from './coverage.js'

const COLORS = {
  red: '#df3e36', orange: '#fb782d', yellow: '#efbf36', green: '#43aa5b',
  teal: '#15a79c', blue: '#4168e0', purple: '#9453d4', pink: '#e9539d',
  black: '#292b31', gray: '#797c86', grey: '#797c86', white: '#f6f6f3',
}
const NUM_WORDS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6,
  seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12,
}

// Context-aware unsupported physics & actuated systems detector.
// Refuses from what the physical object/effect actually IS, never from bare ambiguous words:
//   - "Fire the ball at the target" -> launch verb, NOT thermal/fire
//   - "a pool of light"             -> lighting, NOT water
//   - "a drone-shaped box"          -> rigid box, NOT actuated drone
//   - "a ball floating above floor" -> mid-air placement (caught by 2s settle check), NOT water
// Each refusal names the closest thing the simulator does have.
export const UNSUPPORTED_RULES = [
  {
    category: 'fluid_motion',
    re: /\b(?:splash(?:es|ing|ed)?|waterfall|fountain|ocean\s+waves?|sea\s+waves?|water\s+waves?|flood(?:s|ing|ed)?|rain(?:s|ing|drops?)?)\b|\b(?:pour(?:s|ing|ed)?|spill(?:s|ing|ed)?|spray(?:s|ing|ed)?|leak(?:s|ing|ed)?|drip(?:s|ping|ped)?)\b.*\b(?:water|liquid|juice|milk|oil|paint|coffee|tea)\b|\b(?:water|liquid|juice|milk|oil|paint|coffee|tea)\b.*\b(?:pour(?:s|ing|ed)?|spill(?:s|ing|ed)?|spray(?:s|ing|ed)?|leak(?:s|ing|ed)?|drip(?:s|ping|ped)?)\b/i,
    reason: 'Unsupported: moving fluid (splashes, waves, pouring or spraying water) is not simulated.',
    closest: 'a still water volume where things float, sink or drift in a current',
  },
  {
    category: 'liquid_mixing',
    re: /\b(?:runny|batter|yolk|stir(?:s|red|ring)?|dissolv(?:e|es|ed|ing)|mix(?:es|ed|ing)?\s+(?:in|into|with|together))\b|\bcracks?\s+(?:it\s+)?(?:on|open|against|the\s+egg)\b/i,
    reason: 'Unsupported: runny food and mixing, and things that crack open, are not simulated.',
    closest: 'a solid object that lands in a bowl',
  },
  {
    category: 'cloth_softbody',
    re: /\b(?:cloth|fabric|silk|linen|curtain|bed\s?sheet|blanket|sheet\s+(?:wraps?|folds?|drapes?)|tablecloth|drape|draped|waving\s+flag|flag\s+waving|balloon|inflating|pillow|memory-?foam|foam\s+pillow|soft-?body|deformable|jelly)\b/i,
    reason: 'Unsupported: cloth, fabric, and deformable soft-body physics (flags, curtains, balloons, foam) are not supported.',
    closest: 'a rope, a chain of links, or a stiff panel on a hinge',
  },
  {
    category: 'cutting',
    re: /\b(?:slic(?:e|es|ing|ed)|chop(?:s|ping|ped)?|sawing|sawn)\b|\bcut(?:s|ting)?\s+(?:the\s+|an?\s+)?(?!(?:[a-z]+\s+)?(?:rope|string|cord|chain|cable|link|joint)\b)[a-z]+\s+(?:in\s+half|in\s+two|open|apart|into)\b/i,
    reason: 'Unsupported: cutting or slicing a solid object is not supported.',
    closest: 'two parts held by a joint that breaks above a set force',
  },
  {
    category: 'breakage_destruction',
    re: /\b(?:rips?|ripped|ripping|tears?|tearing|torn)\s+(?:the\s+|an?\s+|it\b|through|apart|open|in\s+half|right)|\b(?:destroy|shatter|shattering|shards?|crumble|crumbling|rubble|fracture|cracking|until\s+it\s+pops|smash\s+into\s+pieces)\b/i,
    reason: 'Unsupported: a solid object cannot fracture, shatter or be destroyed.',
    closest: 'separate blocks held by joints that break above a set force, or a loose stack',
  },
  {
    category: 'thermal_phase',
    re: /\b(?:melt|melting|campfire|on\s+fire|burning|flame|candle|wax|boil|boiling|thermal)\b/i,
    reason: 'Unsupported: thermal simulation, fire, and melting/phase changes are not supported.',
    closest: 'an upward wind zone in place of rising hot air',
  },
  {
    category: 'actuated_machinery',
    re: /\b(?:robot(?:ic)?\s+arm|robot(?:ic)?\s+gripper|forklift|crane\s+truck|with\s+its\s+forks|quadcopter|hovering|propeller)\b|\bdrone\b(?!-?shaped\b)/i,
    reason: 'Unsupported: actuated multi-DOF machinery and powered vehicles (robot arms, grippers, forklifts, drones) are not supported.',
    closest: 'hinges and sliders with motors, conveyor belts and patrolling parts',
  },
]

// The scene format can hold these, but the sentence reader cannot lay them out.
export const ASSISTANT_RULES = [
  {
    category: 'water',
    re: /\b(?:swimming\s+pool|water|underwater|lake|ocean|river|pond|liquid|boat|raft|kayak|submarine|buoyancy|fluid)\b|\bfloating\s+(?:on|in)\s+(?:the\s+|a\s+)?(?:pool|sea)\b/i,
    reason: 'Water works here as a volume that things float in, sink in or drift with.',
  },
  { category: 'conveyor', re: /\bconveyor(?:\s+belts?)?\b/i, reason: 'Conveyor belts work here.' },
  { category: 'magnet', re: /\bmagnet(?:s|ic)?\b/i, reason: 'Magnets work here.' },
  { category: 'rope', re: /\b(?:ropes?|bungee|(?:hangs?|hanging|hung|swings?|swinging)\s+(?:on|from|by)\s+a\s+(?:[a-z0-9.]+\s+){0,3}chain)\b/i, reason: 'Ropes and chains work here.' },
]

export function detectUnsupportedPhysics(text) {
  const s = String(text || '')
  // Strip explicitly rigid "<word>-shaped <primitive>" phrases so e.g. "a drone-shaped box" is not falsely refused.
  const cleaned = s.replace(/\b[a-z]+-shaped\s+(?:box|block|cube|ball|cylinder|cone|target|wall)\b/gi, 'rigid box')
  for (const rule of UNSUPPORTED_RULES) {
    if (rule.re.test(cleaned)) return { category: rule.category, reason: `${rule.reason} Closest: ${rule.closest}.`, closest: rule.closest }
  }
  for (const rule of ASSISTANT_RULES) {
    if (rule.re.test(cleaned)) {
      return { category: rule.category, buildable: true, reason: `${rule.reason} A typed sentence cannot lay it out yet. Copy the instructions to your AI assistant and paste its answer.` }
    }
  }
  return null
}

const r2 = x => Math.round(x * 100) / 100

function normalizeText(raw) {
  let s = String(raw || '').trim()
  s = s.replace(/\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/gi, w => String(NUM_WORDS[w.toLowerCase()]))
  s = s.replace(/(\d)\s*met(?:er|re)s?\b/gi, '$1 m').replace(/(\d)\s*centimet(?:er|re)s?\b/gi, '$1 cm')
  return s
}

function splitSentences(raw) {
  const parts = String(raw || '').trim().replace(/[.?!]+$/, '').split(/(?:[.!?]\s+|\n+|\s*;\s*|\s+goal:\s*)/i)
  return { count: parts.length, sceneText: parts[0] || '', goalText: parts.slice(1).join('. ').trim() }
}

function parseGravity(s, assumptions) {
  if (/\b(?:moon|lunar)\b/i.test(s)) {
    assumptions.push('Used lunar gravity (1.62 m/s²).')
    return 1.62
  }
  if (/\bmars\b/i.test(s)) {
    assumptions.push('Used Mars gravity (3.71 m/s²).')
    return 3.71
  }
  if (/\blow gravity\b/i.test(s)) {
    assumptions.push('No gravity value specified for "low gravity"; used 3.0 m/s².')
    return 3.0
  }
  const m = s.match(/gravity (?:of )?(\d*\.?\d+)/i)
  if (m) return Math.max(0.1, Math.min(30, Number(m[1])))
  return 9.81
}

function parseColor(s, nounRe, fallback) {
  const m = s.match(new RegExp(`\\b(red|orange|yellow|green|teal|blue|purple|pink|black|gray|grey|white)\\s+(?:heavy\\s+|small\\s+|large\\s+)?(?:${nounRe})`, 'i'))
  if (m) return COLORS[m[1].toLowerCase()] || fallback
  return fallback
}

function parseBallMass(s, fallback = 2.0) {
  const kg = s.match(/(\d*\.?\d+)\s*kg\s+(?:[a-z]+\s+)?ball/i)
  if (kg) return Math.max(0.1, Math.min(50, Number(kg[1])))
  if (/\bheavy\s+(?:[a-z]+\s+)?ball\b/i.test(s)) return Math.max(fallback, 6.5)
  if (/\bsmall\s+(?:[a-z]+\s+)?ball\b/i.test(s)) return 0.5
  return fallback
}

function parseCountNear(s, nounRe, fallback, min = 1, max = 20) {
  const m1 = s.match(new RegExp(`\\b(\\d+)\\s*[-\\s]*(?:[a-z]+\\s+)?(?:${nounRe})`, 'i'))
  if (m1) return Math.max(min, Math.min(max, Number(m1[1])))
  const m2 = s.match(new RegExp(`(?:${nounRe})\\s+(?:of\\s+)?(\\d+)\\b`, 'i'))
  if (m2) return Math.max(min, Math.min(max, Number(m2[1])))
  return fallback
}

function parseMetersNear(s, re, fallback, min = 0.2, max = 30) {
  const m = s.match(re)
  if (!m) return fallback
  const val = Number(m[1]) / (m[2]?.toLowerCase() === 'cm' ? 100 : 1)
  return Number.isFinite(val) ? Math.max(min, Math.min(max, val)) : fallback
}

function hasComplexUnsupportedComposition(s) {
  // Complex multi-stage / novel mechanisms that the rule-based writer does not yet synthesize
  // (honestly declined rather than producing a broken partial scene).
  if (/\b(?:spiral|corkscrew|helix|helical)\b/i.test(s)) return 'Curved spiral/helical tracks are not yet synthesized by the local rule-based writer (paste an afterimage-scene JSON or use a model writer).'
  if (/\brube\s+goldberg\b/i.test(s)) return 'Multi-stage Rube Goldberg chains are beyond the local rule-based writer (paste an afterimage-scene JSON or use a model writer).'
  if (/\bdouble\s+pendulum\b/i.test(s)) return 'Chained double pendulums are not yet synthesized by the local rule-based writer.'
  if (/\bstacked\s+tables\b/i.test(s)) return 'Multi-level stacked tables are not yet synthesized by the local rule-based writer.'
  if (/\bpyramid\s+of\b.*\bcans?\b/i.test(s)) return 'Stacked 2D can pyramids are not yet synthesized by the local rule-based writer.'
  if (/\b3\s+hanging\s+pendulums\b/i.test(s)) return 'Multi-pendulum gauntlets are not yet synthesized by the local rule-based writer.'
  if (/\btwo\s+bowling\s+lanes\b/i.test(s)) return 'Multi-lane bowling layouts are not yet synthesized by the local rule-based writer.'
  return null
}

function buildSceneSpecFromPrompt(rawPrompt) {
  const unsupported = detectUnsupportedPhysics(rawPrompt)
  if (unsupported && !unsupported.buildable) return { ok: false, refused: true, reason: unsupported.reason, category: unsupported.category, assumptions: [] }

  const norm = normalizeText(rawPrompt)
  const { count: sentenceCount, sceneText, goalText } = splitSentences(norm)
  if (sentenceCount > 2) return { ok: false, refused: false, reason: 'Use one sentence for the world and one for the goal.', assumptions: [] }
  const s = sceneText.toLowerCase()
  const full = norm.toLowerCase()

  // Reject invalid physical/numeric constraints instead of silently clamping or ignoring them
  const gMatch = full.match(/\bgravity\s+(?:of\s+)?(\d*\.?\d+)\b/)
  if (gMatch && (Number(gMatch[1]) < 0 || Number(gMatch[1]) > 30)) {
    return { ok: false, refused: false, reason: 'Gravity must be between 0 and 30 m/s².', assumptions: [] }
  }
  const deadMatch = goalText.match(/\b(?:within|in under|by)\s+(\d*\.?\d+)\s*(?:s|sec|seconds?)\b/i)
  if (deadMatch && Number(deadMatch[1]) > 10) {
    return { ok: false, refused: false, reason: 'Use a deadline of 10 seconds or less.', assumptions: [] }
  }
  const spMatch = s.match(/\bspaced\s+(\d*\.?\d+)\s*(cm|m)\s+apart\b/)
  if (spMatch) {
    const spM = Number(spMatch[1]) / (spMatch[2] === 'cm' ? 100 : 1)
    if (spM < 0.2) return { ok: false, refused: false, reason: 'Increase the spacing between objects to at least 20 cm.', assumptions: [] }
  }
  if (/\b\d+\s+kg\s+fixed\b/.test(s)) {
    return { ok: false, refused: false, reason: 'Cannot assign mass to a fixed body.', assumptions: [] }
  }
  const distCheck = s.match(/(\d*\.?\d+)\s*(cm|m)\s+(?:away|ahead|apart)\b/)
  if (distCheck) {
    const dm = Number(distCheck[1]) / (distCheck[2] === 'cm' ? 100 : 1)
    if (dm < 1.0 || dm > 40) return { ok: false, refused: false, reason: `Distance ${dm} m is out of valid range (1 m to 40 m).`, assumptions: [] }
  }
  if (/\b(?:2|3|4|5|6|7|8|9|\d{2,})\s+targets\b/.test(s)) {
    return { ok: false, refused: false, reason: 'Ambiguous multiple targets; name which target to hit.', assumptions: [] }
  }
  if (goalText && /\bhit\s+(?:the\s+)?wall\b/i.test(goalText) && !/\bwall\b/.test(s)) {
    return { ok: false, refused: false, reason: 'Goal mentions a wall, but the scene has no wall.', assumptions: [] }
  }

  const complexReason = hasComplexUnsupportedComposition(full)
  if (complexReason) return { ok: false, refused: false, reason: complexReason, assumptions: [] }

  const assumptions = []
  const gravity = parseGravity(full, assumptions)
  const ballColor = parseColor(full, 'ball|basketball|football|pinball', '#df3e36')
  const targetColor = parseColor(full, 'target', '#4168e0')

  // 1. Bowling lane / alley
  if (/\bbowling\b/.test(s)) {
    const pins = parseCountNear(s, 'pins?', 10, 3, 15)
    const mass = parseBallMass(s, 7.0)
    assumptions.push(`Built bowling lane with ${pins} pins and ${mass} kg ball.`)
    const rows = pins >= 10 ? 4 : pins >= 6 ? 3 : 2
    const repeat = (pins === 10 || pins === 6 || pins === 3)
      ? { kind: 'triangle', id: 'pin', rows, apex: [2.8, 0, 0], onTopOf: 'lane', spacingX: 0.56, spacingZ: 0.58, template: { kind: 'domino', name: 'Domino pin', size: [0.22, 0.9, 0.22], dynamic: true, mass: 0.35, friction: 0.35, bounce: 0.25, color: '#f6f6f3' } }
      : { kind: 'row', id: 'pin', count: pins, start: [2.6, 0.57, -0.5 * (pins - 1) * 0.3], step: [0.25, 0, 0.3], template: { kind: 'domino', name: 'Domino pin', size: [0.22, 0.9, 0.22], dynamic: true, mass: 0.35, friction: 0.35, bounce: 0.25, color: '#f6f6f3' } }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Bowling lane · ${pins} pins`, gravity,
        actor: 'bowling_ball', goal: 'Knock over all the pins',
        parts: [
          { id: 'lane', kind: 'box', name: 'Lane deck', pos: [0, 0.06, 0], size: [12, 0.12, 2.6], friction: 0.08, bounce: 0.1, color: '#d8b684' },
          { id: 'gutter_l', kind: 'box', name: 'Left rail', pos: [0, 0.22, -1.42], size: [12, 0.32, 0.2], color: '#383e48' },
          { id: 'gutter_r', kind: 'box', name: 'Right rail', pos: [0, 0.22, 1.42], size: [12, 0.32, 0.2], color: '#383e48' },
          { id: 'bowling_ball', kind: 'ball', name: 'Heavy ball', place: { relation: 'on_top_of', of: 'lane', offset: [-4.6, 0] }, radius: 0.38, dynamic: true, mass, friction: 0.06, bounce: 0.2, color: parseColor(full, 'ball', '#292b31') },
        ],
        repeats: [repeat],
      },
    }
  }

  // 2. Pool / billiards table
  if (/\b(?:pool|billiards?)\s+table\b/.test(s)) {
    const totalBalls = parseCountNear(s, 'balls?', 6, 2, 10)
    const extraCount = Math.max(1, totalBalls - 1)
    assumptions.push(`Built pool table with ${totalBalls} balls and a corner pocket opening.`)
    const extraParts = []
    for (let i = 0; i < extraCount; i++) {
      const row = Math.floor(i / 3)
      const col = i % 3
      extraParts.push({
        id: `pool_${i + 1}`, kind: 'ball', name: `Pool ball ${i + 1}`,
        place: { relation: 'on_top_of', of: 'bed_main', offset: [0.35 + row * 0.55, -0.6 + col * 0.55] },
        radius: 0.22, dynamic: true, mass: 0.8, friction: 0.06, bounce: 0.85, color: '#efbf36',
      })
    }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Pool table · ${totalBalls} balls`, gravity,
        actor: 'red_ball', goal: 'Go through the corner pocket',
        parts: [
          { id: 'bed_main', kind: 'box', name: 'Table bed', pos: [-0.35, 0.90, 0], size: [5.5, 0.16, 3.6], friction: 0.08, bounce: 0.15, color: '#2b7a4b' },
          { id: 'bed_front_r', kind: 'box', name: 'Table bed corner', pos: [2.85, 0.90, -0.45], size: [0.9, 0.16, 2.7], friction: 0.08, bounce: 0.15, color: '#2b7a4b' },
          { id: 'rail_back', kind: 'box', name: 'Back cushion', pos: [-3.22, 1.10, 0], size: [0.24, 0.32, 3.9], bounce: 0.8, color: '#5b3a29' },
          { id: 'rail_left', kind: 'box', name: 'Left cushion', pos: [0.1, 1.10, -1.92], size: [6.8, 0.32, 0.24], bounce: 0.8, color: '#5b3a29' },
          { id: 'rail_right', kind: 'box', name: 'Right cushion', pos: [-0.35, 1.10, 1.92], size: [5.5, 0.32, 0.24], bounce: 0.8, color: '#5b3a29' },
          { id: 'rail_end', kind: 'box', name: 'End cushion', pos: [3.42, 1.10, -0.45], size: [0.24, 0.32, 2.9], bounce: 0.8, color: '#5b3a29' },
          { id: 'red_ball', kind: 'ball', name: 'Red ball', place: { relation: 'on_top_of', of: 'bed_main', offset: [-1.8, 0] }, radius: 0.22, dynamic: true, mass: 0.8, friction: 0.06, bounce: 0.85, color: '#df3e36' },
          ...extraParts,
        ],
        openings: [
          { id: 'corner_pocket', name: 'Corner pocket', kind: 'pocket', axis: 1, plane: 0.90, expectedDir: -1, xMin: 2.4, xMax: 3.3, yMin: 0.82, yMax: 0.98, zMin: 0.9, zMax: 1.8, deps: ['bed_main', 'bed_front_r', 'rail_right', 'rail_end'] },
        ],
      },
    }
  }

  // 3. Staircase
  if (/\bstaircase\b|\bstairs\b/.test(s)) {
    const steps = parseCountNear(s, 'steps?', 6, 3, 10)
    assumptions.push(`Built ${steps}-step descending staircase with ball at top and target pad at bottom.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Staircase · ${steps} steps`, gravity,
        actor: 'ball', goal: 'Hit Target pad',
        parts: [
          { id: 'ball', kind: 'ball', name: 'Top ball', place: { relation: 'at_edge_of', of: 'stairs_step_1', side: '-x', inset: 0.45 }, radius: 0.32, dynamic: true, mass: 1.5, bounce: 0.35, color: ballColor },
          { id: 'bottom_pad', kind: 'box', name: 'Target pad', place: { relation: 'next_to', of: `stairs_step_${steps}`, side: '+x', gap: 0.4, alignY: 'ground' }, size: [1.6, 0.14, 2.4], color: '#43aa5b' },
        ],
        repeats: [
          { kind: 'staircase', id: 'stairs', name: 'Step', steps, start: [-3.0, 0, 0], stepWidth: 2.4, stepDepth: 0.95, stepHeight: 0.34, dir: '+x', descending: true },
        ],
      },
    }
  }

  // 4. Seesaw
  if (/\bseesaw\b/.test(s)) {
    assumptions.push('Placed heavy box on a launch ledge beside the seesaw so the scene settles cleanly before launch.')
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Seesaw launch', gravity,
        actor: 'heavy_box', goal: 'Move Payload ball by at least 50 cm',
        parts: [
          { id: 'stop_l', kind: 'box', name: 'Left stop', pos: [-1.5, 0.14, 0], size: [0.3, 0.28, 1.1], color: '#5d6775' },
          { id: 'stop_r', kind: 'box', name: 'Right rest', pos: [1.45, 0.319, 0], size: [0.3, 0.638, 1.1], color: '#5d6775' },
          { id: 'shelf', kind: 'box', name: 'Drop ledge', pos: [-2.85, 1.65, 0], size: [1.1, 0.16, 1.2], color: '#5d6775' },
          { id: 'payload_ball', kind: 'ball', name: 'Payload ball', place: { relation: 'at_edge_of', of: 'ss.beam', side: '+x', inset: 0.4 }, radius: 0.3, dynamic: true, mass: 0.4, friction: 0.6, bounce: 0.45, color: '#4168e0' },
          { id: 'heavy_box', kind: 'box', name: 'Heavy box', place: { relation: 'on_top_of', of: 'shelf' }, size: [0.75, 0.75, 0.75], dynamic: true, mass: 8.0, color: '#df3e36' },
        ],
        groups: [{ id: 'ss', use: 'seesaw', pos: [0, 0, 0], params: { length: 3.8, width: 1.2, height: 0.62 } }],
      },
    }
  }

  // 4b. Something hanging from a rope or chain, beside a stack or a target
  if (/\b(?:rope|chain|string|cord)\b/.test(s) && /\b(?:hang|hangs|hanging|hung|swing|swings|swinging)\b/.test(s)) {
    const length = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:long\s+)?(?:rope|chain|string|cord)/i, 2, 0.5, 5)
    const load = /\b(?:crate|box|weight|cube)\b.*\b(?:hang|hangs|hanging|hung)\b/.test(s) && !/\bball\b.*\b(?:hang|hangs|hanging|hung)\b/.test(s) ? 'box' : 'ball'
    const count = parseCountNear(s, 'crates?|boxes?|blocks?', 3, 1, 8)
    const mass = Math.max(4, parseBallMass(s, 8))
    const top = r2(length + 0.95), chain = /\bchain\b/.test(s), links = Math.max(3, Math.round(length / 0.3))
    const stack = /\b(?:stack|tower|crates|boxes|blocks)\b/.test(s)
    const name = load === 'ball' ? 'Hanging ball' : 'Hanging crate'
    assumptions.push(`Hung the ${load === 'ball' ? 'ball' : 'crate'} (${mass} kg) from a beam on a ${length} m ${chain ? 'chain of ' + links + ' links' : 'rope'}.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `${name} on a ${chain ? 'chain' : 'rope'}`, gravity,
        actor: 'load', goal: stack ? `Move at least ${Math.max(1, count - 1)} crates` : 'Hit Target',
        parts: [
          { id: 'post_l', kind: 'box', name: 'Post left', pos: [0, r2(top / 2), -1.4], size: [0.24, top, 0.24], color: '#5d6775' },
          { id: 'post_r', kind: 'box', name: 'Post right', pos: [0, r2(top / 2), 1.4], size: [0.24, top, 0.24], color: '#5d6775' },
          { id: 'beam', kind: 'box', name: 'Beam', pos: [0, r2(top + 0.1), 0], size: [0.3, 0.2, 3.1], color: '#383e48' },
          { id: 'load', kind: load, name, size: [0.6, 0.6, 0.6], dynamic: true, mass, bounce: 0.2, color: ballColor,
            ...(chain ? { pos: [0, r2(top - length - 0.3), 0] } : { place: { relation: 'hanging_from', of: 'beam', length } }) },
          ...(stack ? [] : [{ id: 'target', kind: 'box', name: 'Target', pos: [1.6, 0.6, 0], size: [0.6, 1.2, 1.2], color: targetColor }]),
        ],
        repeats: [
          ...(chain ? [{ kind: 'chain', id: 'chain', start: [0, top, 0], from: 'beam', to: 'load', count: links, linkLength: length / links }] : []),
          ...(stack ? [{ kind: 'stack', id: 'crate', count, base: [1.2, 0, 0], gap: 0.002, template: { kind: 'box', name: 'Crate', size: [0.6, 0.45, 0.6], dynamic: true, mass: 0.8, color: '#c98f4e' } }] : []),
        ],
      },
    }
  }

  // 5. Wrecking ball + tower of blocks
  if (/\bwrecking\s+ball\b/.test(s)) {
    const blocks = parseCountNear(s, 'blocks?|boxes?|cubes?', 10, 3, 14)
    const minMove = Math.max(2, Math.min(blocks - 1, Math.round(blocks * 0.75)))
    const blockMass = /\bheavy\s+blocks?\b/i.test(s) ? 1.2 : 0.4
    assumptions.push(`Built hanging wrecking ball (12 kg) on a ball joint beside a ${blocks}-block tower.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Wrecking ball & ${blocks}-block tower`, gravity,
        actor: 'wrecking_ball', goal: `Move at least ${minMove} blocks`,
        parts: [
          { id: 'gantry', kind: 'box', name: 'Crane beam', pos: [-1.2, 5.2, 0], size: [0.4, 0.35, 3.2], color: '#383e48' },
          { id: 'post_l', kind: 'box', name: 'Crane post L', pos: [-1.2, 2.6, -1.5], size: [0.3, 5.2, 0.3], color: '#5d6775' },
          { id: 'post_r', kind: 'box', name: 'Crane post R', pos: [-1.2, 2.6, 1.5], size: [0.3, 5.2, 0.3], color: '#5d6775' },
          { id: 'wrecking_ball', kind: 'ball', name: 'Wrecking ball', place: { relation: 'attached_by_ball_joint', to: 'gantry', pivot: [-1.2, 5.0, 0], offset: [0, -3.1, 0] }, radius: 0.6, dynamic: true, mass: 12.0, bounce: 0.3, color: '#292b31' },
        ],
        repeats: [
          { kind: 'stack', id: 'blk', count: blocks, base: [1.4, 0, 0], gap: 0.002, template: { kind: 'box', name: 'Block', size: [0.95, 0.48, 0.95], dynamic: true, mass: blockMass, friction: 0.6, color: '#4168e0' } },
        ],
      },
    }
  }

  // 6. Table / desk with cup(s)/mug(s) OR boxes on top
  if (/\b(?:table|desk)\b/.test(s) && /\b(?:cup|cups|mug|mugs|box|boxes|blocks?)\b/.test(s)) {
    const isCup = /\b(?:cup|cups|mug|mugs)\b/.test(s)
    if (isCup) {
      const cups = parseCountNear(s, 'cups?|mugs?', 1, 1, 6)
      const label = /\bmug/i.test(s) ? 'Mug' : 'Cup'
      assumptions.push(`No size given for ${label.toLowerCase()}; used 12 cm diameter × 18 cm tall cylinder on a 90 cm high table.`)
      const cupParts = []
      for (let i = 0; i < cups; i++) {
        const zOff = cups === 1 ? 0 : (i - (cups - 1) / 2) * 0.28
        cupParts.push({
          id: `cup_${i + 1}`, kind: 'cylinder', name: cups === 1 ? label : `${label} ${i + 1}`,
          place: { relation: 'on_top_of', of: 'tbl.top', offset: [0.92, zOff] },
          radius: 0.06, height: 0.18, dynamic: true, mass: 0.25, friction: 0.4, color: '#f6f6f3',
        })
      }
      return {
        ok: true, refused: false, assumptions,
        spec: {
          format: SCENE_FORMAT, version: SCENE_VERSION, name: `Table & ${cups} ${label.toLowerCase()}${cups > 1 ? 's' : ''}`, gravity,
          actor: 'striker', goal: cups === 1 ? `Move ${label} by at least 40 cm` : `Move ${label} 1 by at least 30 cm`,
          parts: [
            ...cupParts,
            { id: 'striker', kind: 'ball', name: 'Launch ball', place: { relation: 'at_edge_of', of: 'tbl.top', side: '-x', inset: 0.25 }, radius: 0.14, dynamic: true, mass: 0.9, bounce: 0.4, color: ballColor },
          ],
          groups: [{ id: 'tbl', use: 'table', pos: [0, 0, 0], params: { length: 2.2, width: 1.2, height: 0.9 } }],
        },
      }
    }
    const boxCount = parseCountNear(s, 'boxes?|blocks?', 3, 2, 8)
    assumptions.push(`Built 90 cm high table with a stack of ${boxCount} boxes on top and a launch ball.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Table & ${boxCount} boxes`, gravity,
        actor: 'ball', goal: `Move at least ${Math.max(2, boxCount - 1)} boxes`,
        parts: [
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-3.4, 0.36, 0], radius: 0.36, dynamic: true, mass: 2.5, bounce: 0.4, color: ballColor },
        ],
        groups: [{ id: 'tbl', use: 'table', pos: [1.0, 0, 0], params: { length: 2.2, width: 1.4, height: 0.9 } }],
        repeats: [
          { kind: 'stack', id: 'tbox', count: boxCount, base: [1.0, 0.9, 0], gap: 0.004, template: { kind: 'box', name: 'Box', size: [0.55, 0.45, 0.55], dynamic: true, mass: 0.4, friction: 0.55, color: '#4168e0' } },
        ],
      },
    }
  }

  // 7. Car / truck on icy road approaching a wall
  if (/\b(?:car|truck)\b/.test(s) && /\b(?:icy|ice)\b/.test(s)) {
    const label = /\btruck\b/.test(s) ? 'Truck' : 'Car'
    const dist = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:from|before|to)\s+(?:a |the )?wall/i, 10.0, 4, 18)
    assumptions.push(`Modeled ${label.toLowerCase()} as a sliding rigid box on a low-friction (μ = 0.05) icy road.`)
    const roadLen = Math.max(14, dist + 5)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `${label} on icy road`, gravity,
        actor: 'car', goal: 'Finish within 1.5 m of Stop line without touching Wall',
        parts: [
          { id: 'road', kind: 'box', name: 'Icy road', pos: [0, 0.05, 0], size: [roadLen, 0.1, 3.6], friction: 0.05, bounce: 0.05, color: '#cde4f2' },
          { id: 'car', kind: 'box', name: label, place: { relation: 'on_top_of', of: 'road', offset: [-dist / 2, 0] }, size: [1.5, 0.65, 0.95], dynamic: true, mass: 10.0, friction: 0.05, bounce: 0.1, color: '#df3e36' },
          { id: 'stop_line', kind: 'box', name: 'Stop line', place: { relation: 'on_top_of', of: 'road', offset: [dist / 2 - 1.6, 0], gap: 0.001 }, size: [0.35, 0.02, 3.2], color: '#efbf36' },
          { id: 'wall', kind: 'box', name: 'Wall', place: { relation: 'next_to', of: 'stop_line', side: '+x', gap: 1.4, alignY: 'ground' }, size: [0.45, 2.0, 3.6], color: '#5d6775' },
        ],
      },
    }
  }

  // 8. Basketball hoop / rim (+ optional moving walls)
  if (/\b(?:basketball|hoop|rim)\b/.test(s)) {
    const dist = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:away|ahead|far)/i, 5.0, 2.5, 14)
    const hasMovingWalls = /\bmoving\s+walls?\b/.test(s)
    assumptions.push(`Placed basketball hoop at ${dist} m distance (2.7 m rim height) with a horizontal hoop opening.`)
    const parts = [
      { id: 'basketball', kind: 'ball', name: 'Basketball', pos: [-dist / 2, 0.25, 0], radius: 0.24, dynamic: true, mass: 0.62, bounce: 0.78, color: parseColor(full, 'ball', '#fb782d') },
    ]
    const movers = []
    if (hasMovingWalls) {
      parts.push(
        { id: 'wall_1', kind: 'box', name: 'Moving wall 1', pos: [-0.9, 0.72, 0], size: [0.4, 1.4, 1.4], dynamic: true, mass: 8, friction: 0.02, color: '#df3e36' },
        { id: 'wall_2', kind: 'box', name: 'Moving wall 2', pos: [0.9, 0.72, 0], size: [0.4, 1.4, 1.4], dynamic: true, mass: 8, friction: 0.02, color: '#fb782d' },
      )
      movers.push(
        { type: 'patrol', body: 'wall_1', axis: 'z', origin: 0, amplitude: 1.8, frequency: 0.45, phase: 0, limit: 45 },
        { type: 'patrol', body: 'wall_2', axis: 'z', origin: 0, amplitude: 1.8, frequency: 0.45, phase: 3.1416, limit: 45 },
      )
    }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Basketball hoop · ${dist} m`, gravity,
        actor: 'basketball', goal: 'Throw the ball through the hoop',
        parts, movers,
        groups: [{ id: 'basket', use: 'hoop', pos: [dist / 2, 0, 0], params: { height: 2.7, rimSize: 0.95 } }],
      },
    }
  }

  // 9. Football / soccer / hockey pitch + goal + goalkeeper/goalie
  if (/\b(?:football|soccer|hockey)\b/.test(s) && /\bgoal\b/.test(s)) {
    const isHockey = /\bhockey\b|\bicy\b/.test(s)
    const keeperName = /\bgoalie\b/.test(s) ? 'Goalie' : 'Goalkeeper'
    assumptions.push(`Built ${isHockey ? 'icy hockey rink (μ = 0.05)' : 'football pitch'} with a goal opening and a patrolling ${keeperName.toLowerCase()}.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: isHockey ? 'Hockey rink & goalie' : 'Football pitch & goalkeeper', gravity,
        actor: 'football', goal: `Score a goal without touching ${keeperName}`,
        parts: [
          { id: 'pitch', kind: 'box', name: isHockey ? 'Icy rink' : 'Pitch', pos: [0, 0.04, 0], size: [14, 0.08, 9], friction: isHockey ? 0.05 : 0.32, bounce: 0.25, color: isHockey ? '#cde4f2' : '#4b9b57' },
          { id: 'football', kind: 'ball', name: isHockey ? 'Puck' : 'Football', place: { relation: 'on_top_of', of: 'pitch', offset: [-4.6, 0] }, radius: 0.28, dynamic: true, mass: 0.45, bounce: 0.72, color: isHockey ? '#292b31' : '#f6f6f3' },
          { id: 'keeper', kind: 'box', name: keeperName, place: { relation: 'on_top_of', of: 'pitch', offset: [3.2, 0] }, size: [0.45, 1.5, 0.9], dynamic: true, mass: 6.0, friction: 0.02, color: '#df3e36' },
        ],
        groups: [{ id: 'gf', use: 'goal_frame', pos: [4.6, 0.08, 0], params: { width: 4.4, height: 2.2, depth: 1.2 } }],
        movers: [{ type: 'patrol', body: 'keeper', axis: 'z', origin: 0, amplitude: 1.5, frequency: 0.5, phase: 0, limit: 45 }],
      },
    }
  }

  // 10. Two rooms joined by a doorway (or single room with doorway)
  if (/\b(?:2|two)\s+(?:connected\s+)?rooms?\b/.test(s) || (/\broom\b/.test(s) && /\bdoorway\b/.test(s))) {
    const twoRooms = /\b(?:2|two)\s+(?:connected\s+)?rooms?\b/.test(s)
    const mass = parseBallMass(s, 2.0)
    const hasPendulum = /\bpendulum\b/.test(s)
    assumptions.push(`Built ${twoRooms ? 'two adjoining rooms' : 'room'} with a first-class doorway opening (2.2 m wide × 2.3 m high).`)
    const groups = [
      { id: 'rm', use: 'room', pos: [0, 0, 0], params: { xWall: 0, spanZ: 7.4, height: 2.8, doorWidth: 2.2, doorHeight: 2.3, sideLength: 10.0 } },
    ]
    if (hasPendulum) {
      groups.push({ id: 'pend', use: 'pendulum', pos: [2.2, 0, 0] })
    }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: twoRooms ? 'Two rooms joined by a doorway' : 'Room with a doorway', gravity,
        actor: 'ball', goal: 'Hit Target through the doorway',
        parts: [
          ...(twoRooms ? [
            { id: 'back_l', kind: 'box', name: 'Left room wall', pos: [-5.1, 1.4, 0], size: [0.28, 2.8, 7.4], color: '#797c86' },
            { id: 'back_r', kind: 'box', name: 'Right room wall', pos: [5.1, 1.4, 0], size: [0.28, 2.8, 7.4], color: '#797c86' },
          ] : []),
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-3.4, 0.46, 0], radius: 0.44, dynamic: true, mass, bounce: 0.55, color: ballColor },
          { id: 'target', kind: 'box', name: 'Target', pos: [3.8, 0.8, 0], size: [0.7, 1.6, 1.4], color: targetColor },
        ],
        groups,
      },
    }
  }

  // 11. Trampoline(s) + high platform
  if (/\btrampolines?\b/.test(s)) {
    const count = /\b2\s+trampolines?\b/.test(s) ? 2 : 1
    const platH = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:high|tall)\s+platform/i, 2.6, 1.5, 4.5)
    assumptions.push(`Built ${count} high-bounce trampoline${count > 1 ? 's' : ''} (bounce 0.96) aiming toward a ${platH} m platform.`)
    const groups = count === 2
      ? [
          { id: 'tramp1', use: 'trampoline', pos: [-1.4, 0, 0], params: { width: 2.2, depth: 2.2, bounce: 0.96 } },
          { id: 'tramp2', use: 'trampoline', pos: [1.3, 0, 0], params: { width: 2.2, depth: 2.2, bounce: 0.96 } },
        ]
      : [{ id: 'tramp', use: 'trampoline', pos: [0, 0, 0], params: { width: 2.6, depth: 2.6, bounce: 0.96 } }]
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Trampoline & high platform', gravity,
        actor: 'ball', goal: 'Hit Target',
        parts: [
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.0, 0.42, 0], radius: 0.4, dynamic: true, mass: 1.4, bounce: 0.88, color: ballColor },
          { id: 'platform', kind: 'box', name: 'High platform', pos: [4.2, platH / 2, 0], size: [2.2, platH, 2.4], color: '#5d6775' },
          { id: 'target', kind: 'box', name: 'Target', place: { relation: 'on_top_of', of: 'platform' }, size: [0.9, 1.1, 1.4], color: '#43aa5b' },
        ],
        groups,
      },
    }
  }

  // 12. Pendulum + dominoes
  if (/\bpendulum\b/.test(s) && /\bdomino(?:es|s)?\b/.test(s)) {
    const count = parseCountNear(s, 'domino(?:es|s)?', 5, 2, 12)
    assumptions.push(`Built hinged pendulum aimed into a row of ${count} dominoes.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Pendulum & ${count} dominoes`, gravity,
        actor: 'ball', goal: 'Knock over all the dominoes',
        parts: [
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.2, 0.46, 0], radius: 0.44, dynamic: true, mass: 2.2, bounce: 0.45, color: ballColor },
        ],
        groups: [{ id: 'pend', use: 'pendulum', pos: [-0.6, 0, 0] }],
        repeats: [
          { kind: 'row', id: 'dom', count, start: [0.82, 0.72, 0], step: [0.56, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.18, 1.42, 0.86], dynamic: true, mass: 0.48, friction: 0.72, bounce: 0.05, color: '#15a79c' } },
        ],
      },
    }
  }

  // 13. Long tunnel (+ optional moving walls inside)
  if (/\btunnel\b/.test(s)) {
    const len = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+long/i, 8.4, 4, 16)
    const hasMovers = /\bmoving\s+walls?\b/.test(s)
    assumptions.push(`Built ${len} m tunnel with side walls, roof, and tunnel opening.`)
    const parts = [
      { id: 'tun_l', kind: 'box', name: 'Tunnel wall L', pos: [0, 1.2, -1.7], size: [len, 2.4, 0.28], bounce: 0.65, color: '#5d6775' },
      { id: 'tun_r', kind: 'box', name: 'Tunnel wall R', pos: [0, 1.2, 1.7], size: [len, 2.4, 0.28], bounce: 0.65, color: '#5d6775' },
      { id: 'tun_roof', kind: 'box', name: 'Tunnel roof', pos: [0, 2.54, 0], size: [len, 0.28, 3.68], color: '#383e48' },
      { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-len / 2 - 1.6, 0.46, 0], radius: 0.44, dynamic: true, mass: 2.0, bounce: 0.55, color: ballColor },
      { id: 'target', kind: 'box', name: 'Target', pos: [len / 2 + 1.6, 0.8, 0], size: [0.7, 1.6, 1.8], color: targetColor },
    ]
    const movers = []
    if (hasMovers) {
      parts.push(
        { id: 'mw1', kind: 'box', name: 'Moving wall 1', pos: [-1.4, 0.72, 0], size: [0.35, 1.4, 0.9], dynamic: true, mass: 6, friction: 0.02, color: '#df3e36' },
        { id: 'mw2', kind: 'box', name: 'Moving wall 2', pos: [1.4, 0.72, 0], size: [0.35, 1.4, 0.9], dynamic: true, mass: 6, friction: 0.02, color: '#fb782d' },
      )
      movers.push(
        { type: 'patrol', body: 'mw1', axis: 'z', origin: 0, amplitude: 0.95, frequency: 0.5, phase: 0, limit: 40 },
        { type: 'patrol', body: 'mw2', axis: 'z', origin: 0, amplitude: 0.95, frequency: 0.5, phase: 3.1416, limit: 40 },
      )
    }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Long tunnel · ${len} m`, gravity,
        actor: 'ball', goal: 'Hit Target through the tunnel',
        parts, movers,
        openings: [
          { id: 'tunnel', name: 'Tunnel', kind: 'tunnel', axis: 0, plane: 0, xMin: -len / 2, xMax: len / 2, yMin: 0, yMax: 2.4, zMin: -1.56, zMax: 1.56, wallTop: 2.68, deps: ['tun_l', 'tun_r', 'tun_roof'] },
        ],
      },
    }
  }

  // 14. Pinball table / machine + bumpers
  if (/\bpinball\b/.test(s)) {
    const count = parseCountNear(s, 'bumpers?', 3, 2, 7)
    assumptions.push(`Built walled pinball playfield with ${count} high-bounce bumpers (bounce 0.95).`)
    const bCoords = [
      [0.4, -0.9], [0.4, 0.9], [2.1, 0], [-0.9, 0], [1.9, -1.1], [1.9, 1.1], [-0.9, 1.0],
    ]
    const bColors = ['#efbf36', '#e9539d', '#15a79c', '#fb782d', '#43aa5b', '#9453d4', '#4168e0']
    const bumpers = Array.from({ length: count }, (_, i) => ({
      id: `bumper_${i + 1}`, kind: 'cylinder', name: `Bumper ${i + 1}`,
      place: { relation: 'on_top_of', of: 'playfield', offset: bCoords[i] },
      radius: 0.45, height: 0.55, bounce: 0.95, color: bColors[i % bColors.length],
    }))
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Pinball table · ${count} bumpers`, gravity,
        actor: 'pinball', goal: 'Hit all bumpers',
        parts: [
          { id: 'playfield', kind: 'box', name: 'Playfield', pos: [0, 0.06, 0], size: [7.6, 0.12, 4.4], friction: 0.04, bounce: 0.2, color: '#293241' },
          { id: 'wall_l', kind: 'box', name: 'Left rail', pos: [0, 0.4, -2.32], size: [7.8, 0.68, 0.24], bounce: 0.85, color: '#3d5a80' },
          { id: 'wall_r', kind: 'box', name: 'Right rail', pos: [0, 0.4, 2.32], size: [7.8, 0.68, 0.24], bounce: 0.85, color: '#3d5a80' },
          { id: 'wall_top', kind: 'box', name: 'Top rail', pos: [3.92, 0.4, 0], size: [0.24, 0.68, 4.88], bounce: 0.85, color: '#3d5a80' },
          { id: 'wall_bot', kind: 'box', name: 'Bottom rail', pos: [-3.92, 0.4, 0], size: [0.24, 0.68, 4.88], bounce: 0.85, color: '#3d5a80' },
          ...bumpers,
          { id: 'pinball', kind: 'ball', name: 'Pinball', place: { relation: 'on_top_of', of: 'playfield', offset: [-2.8, 0] }, radius: 0.24, dynamic: true, mass: 0.8, friction: 0.03, bounce: 0.92, color: '#f6f6f3' },
        ],
      },
    }
  }

  // 15. Windy bridge
  if (/\bbridge\b/.test(s) && /\bwindy?\b/.test(s)) {
    const dist = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:away|ahead)/i, 8.6, 5, 16)
    const mass = parseBallMass(s, 2.0)
    const hasWall = /\bwall\b/.test(s)
    const wallH = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:tall|high)/i, 1.5, 0.5, 4)
    assumptions.push(`Built elevated bridge deck with lateral crosswind force field (+Z 4.5 m/s²).`)
    const parts = [
      { id: 'deck', kind: 'box', name: 'Bridge deck', pos: [0, 0.4, 0], size: [dist + 3.2, 0.8, 3.2], friction: 0.28, color: '#8a7a68' },
      { id: 'ball', kind: 'ball', name: 'Launch ball', place: { relation: 'on_top_of', of: 'deck', offset: [-dist / 2, 0] }, radius: 0.42, dynamic: true, mass, bounce: 0.45, color: ballColor },
      { id: 'target', kind: 'box', name: 'Target', place: { relation: 'on_top_of', of: 'deck', offset: [dist / 2, 0] }, size: [0.8, 1.5, 1.6], color: targetColor },
    ]
    if (hasWall) {
      parts.push({ id: 'mid_wall', kind: 'box', name: 'Wall', place: { relation: 'on_top_of', of: 'deck', offset: [0, 0] }, size: [0.4, wallH, 2.6], color: '#5d6775' })
    }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Windy bridge', gravity,
        actor: 'ball', goal: hasWall ? 'Hit Target without touching Wall' : 'Hit Target',
        parts,
        fields: [{ type: 'wind', acceleration: [0, 0, 4.5], center: [0.6, 2.0, 0], size: [Math.max(2.0, dist - 2.0), 6.0, 7.0] }],
      },
    }
  }

  // 16. Moving / sliding walls
  if (/\b(?:moving|sliding)\s+walls?\b/.test(s)) {
    assumptions.push('Built two out-of-phase patrolling walls between the launch ball and target.')
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Ball between two moving walls', gravity,
        actor: 'ball', goal: 'Hit Target without touching Moving wall 1 and avoid Moving wall 2',
        parts: [
          { id: 'wall_1', kind: 'box', name: 'Moving wall 1', pos: [-0.8, 0.72, 0], size: [0.4, 1.4, 1.6], dynamic: true, mass: 8, friction: 0.02, color: '#df3e36' },
          { id: 'wall_2', kind: 'box', name: 'Moving wall 2', pos: [1.8, 0.72, 0], size: [0.4, 1.4, 1.6], dynamic: true, mass: 8, friction: 0.02, color: '#fb782d' },
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.6, 0.46, 0], radius: 0.44, dynamic: true, mass: 2.0, bounce: 0.5, color: ballColor },
          { id: 'target', kind: 'box', name: 'Target', pos: [5.2, 0.8, 0], size: [0.7, 1.6, 1.6], color: '#43aa5b' },
        ],
        movers: [
          { type: 'patrol', body: 'wall_1', axis: 'z', origin: 0, amplitude: 2.0, frequency: 0.45, phase: 0, limit: 48 },
          { type: 'patrol', body: 'wall_2', axis: 'z', origin: 0, amplitude: 2.0, frequency: 0.45, phase: 3.1416, limit: 48 },
        ],
      },
    }
  }

  // 17. Windmill blocking target
  if (/\bwindmill\b/.test(s)) {
    assumptions.push('Built spinning windmill blade on a motorized hinge in front of the target.')
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Windmill & target', gravity,
        actor: 'ball', goal: /\bwithout\s+touching\b/i.test(goalText) ? 'Hit Target without touching Blade' : 'Hit Target',
        parts: [
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.4, 0.44, 0], radius: 0.42, dynamic: true, mass: 2.0, bounce: 0.5, color: ballColor },
          { id: 'target', kind: 'box', name: 'Target', pos: [4.2, 1.1, 0], size: [0.7, 2.2, 1.6], color: targetColor },
        ],
        groups: [{ id: 'wm', use: 'windmill', pos: [0, 0, 0], params: { height: 2.4, bladeLength: 3.2, speed: 2.6 } }],
      },
    }
  }

  // 18. Maze (honest 0/255 single-launch benchmark preserved!)
  if (/\bmaze\b/.test(s)) {
    assumptions.push('Built 3-barrier staggered maze corridor with doorway openings (honest single-launch benchmark).')
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Maze corridor', gravity,
        actor: 'ball', goal: 'Hit Target through the maze',
        parts: [
          { id: 'side_l', kind: 'box', name: 'Maze wall L', pos: [0, 1.2, -3.2], size: [12.4, 2.4, 0.3], color: '#5d6775' },
          { id: 'side_r', kind: 'box', name: 'Maze wall R', pos: [0, 1.2, 3.2], size: [12.4, 2.4, 0.3], color: '#5d6775' },
          { id: 'b1', kind: 'box', name: 'Maze barrier 1', pos: [-2.4, 1.2, -0.8], size: [0.35, 2.4, 4.5], color: '#797c86' },
          { id: 'b2', kind: 'box', name: 'Maze barrier 2', pos: [0.4, 1.2, 0.8], size: [0.35, 2.4, 4.5], color: '#797c86' },
          { id: 'b3', kind: 'box', name: 'Maze barrier 3', pos: [3.2, 1.2, -0.8], size: [0.35, 2.4, 4.5], color: '#797c86' },
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.8, 0.44, 0], radius: 0.42, dynamic: true, mass: 2.0, bounce: 0.6, color: ballColor },
          { id: 'target', kind: 'box', name: 'Target', pos: [5.2, 0.8, 0], size: [0.7, 1.6, 1.4], color: targetColor },
        ],
        openings: [
          { id: 'maze_1', name: 'Maze gap 1', kind: 'opening', axis: 0, plane: -2.4, xMin: -2.58, xMax: -2.22, yMin: 0, yMax: 2.4, zMin: 1.45, zMax: 3.05, wallTop: 2.4, deps: ['b1', 'side_r'] },
          { id: 'maze_2', name: 'Maze gap 2', kind: 'opening', axis: 0, plane: 0.4, xMin: 0.22, xMax: 0.58, yMin: 0, yMax: 2.4, zMin: -3.05, zMax: -1.45, wallTop: 2.4, deps: ['b2', 'side_l'] },
          { id: 'maze_3', name: 'Maze gap 3', kind: 'opening', axis: 0, plane: 3.2, xMin: 3.02, xMax: 3.38, yMin: 0, yMax: 2.4, zMin: 1.45, zMax: 3.05, wallTop: 2.4, deps: ['b3', 'side_r'] },
        ],
      },
    }
  }

  // 19. Ramp into stack of boxes OR ramp + target
  if (/\bramp\b/.test(s)) {
    const hasStack = /\b(?:stack|boxes|blocks|cubes)\b/.test(s)
    if (hasStack) {
      const count = parseCountNear(s, 'boxes?|blocks?|cubes?', 4, 2, 8)
      assumptions.push(`Built ramp aimed into a stack of ${count} boxes.`)
      return {
        ok: true, refused: false, assumptions,
        spec: {
          format: SCENE_FORMAT, version: SCENE_VERSION, name: `Ramp into stack of ${count} boxes`, gravity,
          actor: 'ball', goal: `Move at least ${Math.max(2, count - 1)} blocks`,
          parts: [
            { id: 'ramp', kind: 'ramp', name: 'Ramp', pos: [-2.6, 0.55, 0], size: [3.2, 1.1, 1.8], rot: [0, 0, 0], friction: 0.15, color: '#efbf36' },
            { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-3.9, 1.48, 0], radius: 0.36, dynamic: true, mass: 3.5, bounce: 0.35, color: ballColor, expectMotion: true },
          ],
          repeats: [
            { kind: 'stack', id: 'box', count, base: [1.8, 0, 0], gap: 0.004, template: { kind: 'box', name: 'Block', size: [0.85, 0.85, 0.85], dynamic: true, mass: 0.45, friction: 0.45, color: '#4168e0' } },
          ],
        },
      }
    }
    const dist = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:away|ahead)/i, 7.0, 3, 16)
    assumptions.push(`Built jump ramp aimed toward a target ${dist} m from the ball.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Ramp & target · ${dist} m`, gravity,
        actor: 'ball', goal: 'Hit Target',
        parts: [
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-dist / 2, 0.44, 0], radius: 0.42, dynamic: true, mass: 2.0, bounce: 0.45, color: ballColor },
          { id: 'ramp', kind: 'ramp', name: 'Ramp', pos: [-0.4, 0.5, 0], size: [2.8, 1.0, 1.8], rot: [0, 180, 0], friction: 0.12, color: '#efbf36' },
          { id: 'target', kind: 'box', name: 'Target', pos: [dist / 2, 0.8, 0], size: [0.8, 1.6, 1.6], color: targetColor },
        ],
      },
    }
  }

  // 20. Ring of dominoes around a target
  if (/\bring\s+of\b/.test(s) && /\bdomino/.test(s)) {
    const count = parseCountNear(s, 'domino(?:es|s)?', 6, 3, 14)
    assumptions.push(`Built a ring of ${count} dominoes surrounding a central target.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Ring of ${count} dominoes`, gravity,
        actor: 'ball', goal: 'Hit Target',
        parts: [
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.6, 0.44, 0], radius: 0.42, dynamic: true, mass: 2.5, bounce: 0.5, color: ballColor },
          { id: 'target', kind: 'box', name: 'Target', pos: [1.5, 0.8, 0], size: [0.8, 1.6, 0.8], color: targetColor },
        ],
        repeats: [
          { kind: 'ring', id: 'rdom', count, center: [1.5, 0.6, 0], radius: 1.7, faceCenter: true, template: { kind: 'domino', name: 'Domino', size: [0.16, 1.2, 0.6], dynamic: true, mass: 0.4, friction: 0.65, color: '#15a79c' } },
        ],
      },
    }
  }

  // 21. Grid of blocks/boxes
  if (/\bgrid\b/.test(s) && /\b(?:blocks?|boxes?)\b/.test(s)) {
    const mGrid = s.match(/(\d+)\s*x\s*(\d+)/)
    const count = mGrid ? Number(mGrid[1]) * Number(mGrid[2]) : parseCountNear(s, 'blocks?|boxes?', 9, 4, 16)
    const cols = mGrid ? Number(mGrid[1]) : Math.ceil(Math.sqrt(count))
    const rows = mGrid ? Number(mGrid[2]) : Math.ceil(count / cols)
    const mass = parseBallMass(s, 6.0)
    const minMove = parseCountNear(goalText.toLowerCase(), 'blocks?|boxes?', Math.max(2, Math.floor(count / 2)), 1, count)
    assumptions.push(`Built ${rows}×${cols} grid of blocks with a ${mass} kg launch ball.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Grid of ${rows * cols} blocks`, gravity,
        actor: 'ball', goal: `Move at least ${minMove} blocks`,
        parts: [
          { id: 'ball', kind: 'ball', name: 'Heavy ball', pos: [-3.8, 0.46, 0], radius: 0.44, dynamic: true, mass, bounce: 0.4, color: ballColor },
        ],
        repeats: [
          { kind: 'grid', id: 'gblk', rows, cols, origin: [1.0, 0.36, -(cols - 1) * 0.48], stepX: 0.96, stepZ: 0.96, template: { kind: 'box', name: 'Block', size: [0.7, 0.72, 0.7], dynamic: true, mass: 0.45, friction: 0.5, color: '#4168e0' } },
        ],
      },
    }
  }

  // 22. Wall H m tall + target (or dominoes behind wall)
  if (/\bball\b/.test(s) && /\bwall\b/.test(s) && /\b(?:target|domino)/.test(s)) {
    const wallH = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:tall|high)/i, 2.0, 0.4, 6.0)
    const dist = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:away|ahead|apart)/i, 8.0, 4.0, 18.0)
    const mass = parseBallMass(s, 2.0)
    const hasDominoes = /\bdomino/.test(s)
    assumptions.push(`Built ${wallH} m tall wall midway between launch ball and ${hasDominoes ? 'dominoes' : 'target'} (${dist} m span).`)
    if (hasDominoes) {
      const domCount = parseCountNear(s, 'domino(?:es|s)?', 4, 2, 10)
      return {
        ok: true, refused: false, assumptions,
        spec: {
          format: SCENE_FORMAT, version: SCENE_VERSION, name: `Wall (${wallH} m) & ${domCount} dominoes`, gravity,
          actor: 'ball', goal: 'Knock over all the dominoes without touching Wall',
          parts: [
            { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-dist / 2, 0.44, 0], radius: 0.42, dynamic: true, mass, bounce: 0.5, color: ballColor },
            { id: 'wall', kind: 'box', name: 'Wall', pos: [0, wallH / 2, 0], size: [0.45, wallH, 3.2], color: '#5d6775' },
          ],
          repeats: [
            { kind: 'row', id: 'dom', count: domCount, start: [dist / 2 - 1.2, 0.72, 0], step: [0.56, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.18, 1.42, 0.86], dynamic: true, mass: 0.45, friction: 0.7, bounce: 0.05, color: '#15a79c' } },
          ],
        },
      }
    }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Wall (${wallH} m) & target`, gravity,
        actor: 'ball', goal: 'Hit Target without touching Wall',
        parts: [
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-dist / 2, 0.44, 0], radius: 0.42, dynamic: true, mass, bounce: 0.5, color: ballColor },
          { id: 'target', kind: 'box', name: 'Target', pos: [dist / 2, 0.85, 0], size: [0.85, 1.7, 1.6], color: targetColor },
          { id: 'wall', kind: 'box', name: 'Wall', place: { relation: 'between', a: 'ball', b: 'target', alignY: 'ground' }, size: [0.45, wallH, 3.2], color: '#5d6775' },
        ],
      },
    }
  }

  // 23. Row of dominoes (+ optional target at end)
  if (/\bdomino(?:es|s)?\b/.test(s)) {
    const count = parseCountNear(s, 'domino(?:es|s)?', 5, 2, 14)
    const mass = parseBallMass(s, 3.0)
    const hasTarget = /\btarget\b/.test(s)
    assumptions.push(`Built row of ${count} dominoes spaced 56 cm apart.`)
    const parts = [
      { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-3.2, 0.44, 0], radius: 0.42, dynamic: true, mass, bounce: 0.45, color: ballColor },
    ]
    if (hasTarget) {
      parts.push({ id: 'target', kind: 'box', name: 'Target', pos: [-0.6 + count * 0.56 + 0.35, 0.8, 0], size: [0.65, 1.6, 1.2], color: targetColor })
    }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Row of ${count} dominoes`, gravity,
        actor: 'ball', goal: hasTarget && /\bvia\b/i.test(goalText) ? 'Hit Target via Domino ' + count : (hasTarget ? 'Hit Target' : 'Knock over all the dominoes'),
        parts,
        repeats: [
          { kind: 'row', id: 'dom', count, start: [-0.6, 0.72, 0], step: [0.56, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.18, 1.42, 0.86], dynamic: true, mass: 0.48, friction: 0.72, bounce: 0.05, color: '#15a79c' } },
        ],
      },
    }
  }

  // 24. Ball on a high shelf hitting target on floor
  if (/\bshelf\b/.test(s) && /\bball\b/.test(s) && /\btarget\b/.test(s)) {
    const shelfH = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:high|tall)/i, 2.0, 0.8, 5.0)
    const dist = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:away|ahead)/i, 5.0, 2.5, 14.0)
    assumptions.push(`Placed launch ball on a ${shelfH} m shelf aimed at a floor target ${dist} m away.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `High shelf (${shelfH} m) & target`, gravity,
        actor: 'ball', goal: 'Hit Target',
        parts: [
          { id: 'shelf', kind: 'box', name: 'Shelf', pos: [-dist / 2, shelfH - 0.1, 0], size: [1.6, 0.2, 1.6], color: '#5d6775' },
          { id: 'ball', kind: 'ball', name: 'Launch ball', place: { relation: 'on_top_of', of: 'shelf' }, radius: 0.36, dynamic: true, mass: 2.0, bounce: 0.45, color: ballColor },
          { id: 'target', kind: 'box', name: 'Target', pos: [dist / 2, 0.65, 0], size: [0.9, 1.3, 1.4], color: targetColor },
        ],
      },
    }
  }

  // 25. Stack / tower of boxes or cylinders + ball
  if (/\b(?:stack|tower)\s+of\b/.test(s) && /\b(?:boxes?|blocks?|cylinders?)\b/.test(s)) {
    const isCyl = /\bcylinders?\b/.test(s)
    const count = parseCountNear(s, isCyl ? 'cylinders?' : 'boxes?|blocks?', 4, 2, 10)
    const hasPedestal = /\bpedestal\b/.test(s)
    const baseY = hasPedestal ? 0.5 : 0
    assumptions.push(`Built stack of ${count} ${isCyl ? 'cylinders' : 'boxes'}${hasPedestal ? ' on a pedestal' : ''}.`)
    const parts = [
      { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-3.4, 0.44, 0], radius: 0.42, dynamic: true, mass: 3.0, bounce: 0.45, color: ballColor },
    ]
    if (hasPedestal) {
      parts.push({ id: 'pedestal', kind: 'cylinder', name: 'Pedestal', pos: [1.6, 0.25, 0], radius: 0.9, height: 0.5, color: '#5d6775' })
    }
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Stack of ${count} ${isCyl ? 'cylinders' : 'boxes'}`, gravity,
        actor: 'ball', goal: isCyl ? 'Move Cylinder 1 by at least 30 cm' : `Move at least ${Math.max(2, count - 1)} boxes`,
        parts,
        repeats: [
          {
            kind: 'stack', id: 'stk', count, base: [1.6, baseY, 0], gap: 0.004,
            template: isCyl
              ? { kind: 'cylinder', name: 'Cylinder', radius: 0.35, height: 0.55, dynamic: true, mass: 0.45, friction: 0.55, color: '#4168e0' }
              : { kind: 'box', name: 'Box', size: [0.8, 0.72, 0.8], dynamic: true, mass: 0.45, friction: 0.55, color: '#4168e0' },
          },
        ],
      },
    }
  }

  // 26. Direct ball + target shot (Moon / Mars / Earth gravity, distance D m away)
  if (/\bball\b/.test(s) && /\btarget\b/.test(s) && !/\b(?:pendulum|seesaw|table|stairs|hoop)\b/.test(s)) {
    const dist = parseMetersNear(s, /(\d*\.?\d+)\s*(cm|m)\s+(?:away|ahead|apart)/i, 8.0, 2.0, 22.0)
    const mass = parseBallMass(s, 2.0)
    assumptions.push(`Placed launch ball and target ${dist} m apart under ${gravity} m/s² gravity.`)
    return {
      ok: true, refused: false, assumptions,
      spec: {
        format: SCENE_FORMAT, version: SCENE_VERSION, name: `Target shot · ${dist} m (${gravity} m/s²)`, gravity,
        actor: 'ball', goal: 'Hit Target',
        parts: [
          { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-dist / 2, 0.44, 0], radius: 0.42, dynamic: true, mass, bounce: 0.5, color: ballColor },
          { id: 'target', kind: 'box', name: 'Target', pos: [dist / 2, 0.85, 0], size: [0.9, 1.7, 1.6], color: targetColor },
        ],
      },
    }
  }

  return { ok: false, refused: false, reason: 'Could not map prompt to an afterimage-scene v1 layout with the local rule-based writer.', assumptions }
}

// Writer 1: Legacy pre-Commit-3 baseline (wraps buildLegacyPrompt injected by caller)
export function createLegacyGrammarWriter(buildLegacyFn) {
  return {
    name: 'legacy-grammar (b86afaf)',
    async generate(prompt, opts = {}) {
      try {
        const res = buildLegacyFn(prompt, opts.seed ?? 1)
        return { ok: true, refused: false, ...res, assumptions: res.defaults || [] }
      } catch (err) {
        return { ok: false, refused: false, reason: err.message, assumptions: [] }
      }
    },
  }
}

// Writer 2: Upgraded local rule-based writer emitting afterimage-scene v1 JSON
export const localSceneWriter = {
  name: 'local-scene-v1',
  async generate(prompt, opts = {}) {
    const built = buildSceneSpecFromPrompt(prompt)
    if (built.refused || !built.ok) return built
    try {
      const compiled = compileScene(
        { ...built.spec, assumptions: [...(built.spec.assumptions || []), ...(built.assumptions || [])], _source: prompt },
        { runSettle: Boolean(opts.runSettle), runRapierPreflight: Boolean(opts.runRapierPreflight) },
      )
      return {
        ok: true, refused: false, spec: built.spec,
        ...compiled,
        assumptions: built.assumptions,
      }
    } catch (err) {
      return { ok: false, refused: false, reason: err.message, spec: built.spec, assumptions: built.assumptions }
    }
  },
}

export function tryWriteLocalScene(prompt) {
  return buildSceneSpecFromPrompt(prompt)
}

// Writer 3: Pasted afterimage-scene v1 JSON writer (for external assistants/users)
export const jsonSceneWriter = {
  name: 'pasted-scene-json',
  async generate(jsonOrSpec, opts = {}) {
    let parsed
    try {
      parsed = typeof jsonOrSpec === 'string' ? JSON.parse(jsonOrSpec) : jsonOrSpec
    } catch (err) {
      return { ok: false, refused: false, reason: 'Invalid JSON: ' + err.message, assumptions: [] }
    }
    if (parsed?.refused) {
      return { ok: false, refused: true, reason: String(parsed.reason || 'Unsupported physics.'), assumptions: [] }
    }
    try {
      const compiled = compileScene(parsed, { runSettle: Boolean(opts.runSettle), runRapierPreflight: Boolean(opts.runRapierPreflight) })
      return { ok: true, refused: false, spec: parsed, ...compiled, assumptions: compiled.assumptions || [] }
    } catch (err) {
      return { ok: false, refused: false, reason: err.message, spec: parsed, assumptions: [] }
    }
  },
}

// Formal JSON Schemas for Ollama structured output (`format: schema`, not just `format: 'json'`).
export const REQUIREMENTS_JSON_SCHEMA = {
  type: 'object',
  required: ['refused', 'reason', 'objects', 'excluded', 'gravity', 'relations', 'user_goal'],
  properties: {
    refused: { type: 'boolean' },
    reason: { type: 'string' },
    objects: {
      type: 'array',
      items: {
        type: 'object',
        required: ['name', 'count', 'kind', 'dynamic'],
        properties: {
          name: { type: 'string' },
          count: { type: 'integer', minimum: 1 },
          kind: { type: 'string', enum: ['ball', 'box', 'cylinder', 'cone', 'ramp', 'domino', 'group', 'opening'] },
          dynamic: { type: 'boolean' },
          size_m: { type: 'number' },
        },
      },
    },
    excluded: { type: 'array', items: { type: 'string' } },
    gravity: { type: 'number' },
    relations: { type: 'array', items: { type: 'string' } },
    user_goal: { type: 'string' },
  },
}

export const SCENE_JSON_SCHEMA = {
  type: 'object',
  required: ['format', 'version', 'name', 'gravity', 'actor', 'goal', 'parts', 'assumptions'],
  properties: {
    refused: { type: 'boolean' },
    reason: { type: 'string' },
    format: { type: 'string', enum: ['afterimage-scene'] },
    version: { type: 'integer', enum: [1] },
    name: { type: 'string' },
    gravity: { type: 'number' },
    actor: { type: 'string' },
    goal: { type: 'string' },
    goal_checks: { type: 'array', items: { type: 'object' } },
    claims: { type: 'array', items: { type: 'object' } },
    assumptions: { type: 'array', items: { type: 'string' } },
    parts: { type: 'array', items: { type: 'object' } },
    repeats: { type: 'array', items: { type: 'object' } },
    groups: { type: 'array', items: { type: 'object' } },
    openings: { type: 'array', items: { type: 'object' } },
    joints: { type: 'array', items: { type: 'object' } },
    links: { type: 'array', items: { type: 'object' } },
    water: { type: 'array', items: { type: 'object' } },
    surfaces: { type: 'array', items: { type: 'object' } },
    magnets: { type: 'array', items: { type: 'object' } },
    triggers: { type: 'array', items: { type: 'object' } },
    fields: { type: 'array', items: { type: 'object' } },
    movers: { type: 'array', items: { type: 'object' } },
  },
}

export const REQUIREMENTS_SYSTEM_PROMPT = `You extract an exact checklist of physical requirements from a user's 3D physics scene description.
Rules:
1. If the user asks for unsupported physics (splashing/pouring/waves, cloth/fabric/soft-body, shattering/cutting/destroying solid objects, melting/fire/thermal, or robot arms/forklifts/drones), set "refused": true and name the unsupported feature and the closest supported one in "reason".
   Water that things float or sink in, currents, ropes, chains, springs, motors, joints that break, conveyor belts, launch pads, ice, sticky surfaces, magnets, wind, buttons and timers ARE supported.
   Do NOT refuse rigid-body launch verbs like "Fire the ball", lighting like "a pool of light", or rigid shapes like "a drone-shaped box".
2. Otherwise set "refused": false and list EVERY object, exact count, explicit size, explicit exclusion (e.g. "no goalkeeper" -> excluded: ["goalkeeper"]), gravity (default 9.81; Moon 1.62; Mars 3.71), spatial relations, and copy the user's goal sentence VERBATIM into "user_goal" (empty string only if no goal sentence was given). Never alter or weaken the user's goal.`

export const CLAIMS_REFERENCE = `"claims" array (REQUIRED). It only tells Afterimage WHICH parts each phrase means:
  {"phrase":"three hurdles", "parts":["hurdle_1","hurdle_2","hurdle_3"]}
  {"phrase":"a kitchen table", "parts":["tbl"]}            (a whole group by its id)
  {"phrase":"a crate 8 m from the ball", "parts":["crate"], "of":["ball"]}
Quote the phrase word for word from the user's scene sentence and list every part it means. One claim per object.
Afterimage reads the sentence itself and measures the built scene. It does not use counts, sizes, relations or tolerances written in a claim, so claims cannot make a wrong scene pass. It measures:
- how many (each part counts once, copies in the same place do not count, "crates" means at least 2)
- sizes (tall = height, wide, long, thick, radius), distances (from the object the sentence names, else from the launch object), angles, mass in kg, colour, gravity, wind strength and direction
- placement: on, in, inside, above, under, between, behind, in front of, next to, near, left of, right of, against, across, at the top, bottom, edge or end
- stack, row, ring and grid shapes, and words such as hanging, swinging, moving, spinning, leaning, tilted, heavy, tall, icy, bouncy
- shape: a ball is a ball, a crate is a box, a wall stands on the floor, a table has a top on legs, a hoop or doorway has an opening with a frame around it
Rules:
- Name each part with the word the user used ("Table", not "Box 3").
- Things rest on something. Only leave a part in the air when the sentence says so, and hold it with a post, beam or joint.
- Fixed parts must not run into each other.
- goal_checks must test what the goal sentence says, as strictly: "all" means every one, "knock over" needs topple, "off the table" needs offSupport, "within 1 s" needs a deadline, "without touching" needs avoid for each such object.
- Parts that the sentence does not mention are listed to the user as not checked, so add only what the scene needs.`

export const GOAL_CHECKS_REFERENCE = `Supported "goal_checks" entries (one line each; use part IDs or opening IDs, keep user's exact sentence in "goal"):
- hit:           {"kind":"hit", "target":"target_id", "via?":"relay_id", "after?":"earlier_id", "deadline?":4}
- avoid:         {"kind":"avoid", "target":"wall_id"}
- avoidAll:      {"kind":"avoidAll", "targets":["h1","h2","h3"], "type":"hurdles"}
- hitAll:        {"kind":"hitAll", "targets":["b1","b2","b3"], "type":"bumpers"}
- hitAny:        {"kind":"hitAny", "targets":["c1","c2"], "type":"crates"}
- through:       {"kind":"through", "apertures":["doorway_id"], "boundTarget?":"target_id", "expectedDir?":1}
- avoidAperture: {"kind":"avoidAperture", "apertures":["doorway_id"], "scope":"always|beforeHit", "boundTarget?":"target_id"}
- inside:        {"kind":"inside", "opening":"bucket_id", "stop?":true}  (or "name":"zone", "bounds":{"xMin":1,"xMax":2,"yMin":0,"yMax":1,"zMin":-1,"zMax":1})
- near:          {"kind":"near", "target":"stop_line", "value":1.5}
- on:            {"kind":"on", "target":"platform_id", "stop?":true}
- travel:        {"kind":"travel", "value":5.0}
- rise:          {"kind":"rise", "value":2.0}
- topple:        {"kind":"topple", "targets":["pin_1","pin_2"], "count":1, "mode":"at_least|exact|at_most", "value":60, "type":"pins", "causedBy?":["dom_1","dom_2","dom_3"]}
- move:          {"kind":"move", "targets":["box_1","box_2"], "count":2, "mode":"at_least|exact|at_most", "value":0.05, "type":"boxes", "causedBy?":["d1","d2"]}
- offSupport:    {"kind":"offSupport", "subject":"cone", "support":"box"}  (multi-target: {"kind":"offSupport", "subjects":["cup_1","cup_2","cup_3"], "support":"tbl.top", "count":2, "mode":"exact|at_least|at_most", "type":"cups"})
- onSurface:     {"kind":"onSurface", "subject":"book", "surface":"floor", "stop?":false}  (multi-target: "subjects":["b1","b2"], "count":2, "mode":"exact|at_least|at_most", "type":"books")
- broken:        {"kind":"broken", "target":"rope_id", "deadline?":3}  (rope, spring or joint id with a "breakForce"; for a chain use its repeat id; "targets" with "count" for several)
- triggered:     {"kind":"triggered", "trigger":"button", "deadline?":3}
- stays:         {"kind":"stays", "subjects":["block_1","block_2"], "seconds":4}  (no listed part drops 10 cm or tips 30 degrees in that time)
- floats / sinks: {"kind":"floats", "subject":"raft"}  or  {"kind":"sinks", "subject":"stone"}  (state at the end of the run)
- crossGap:      {"kind":"crossGap", "gapMin":-1.0, "gapMax":1.0, "groundY":0, "axis":0, "dir":1}
- afterEvent:    {"kind":"afterEvent", "subject":"gate", "event":"opens|tilts|moves", "threshold":20, "target":"target"}
- chain:         {"kind":"chain", "sequence":["dom_1","dom_2","dom_3","dom_4"], "noSkip":true}  (or relay: {"kind":"chain", "via":"paddle", "targets":["dom_1","dom_2"]})`

export const MECHANISMS_REFERENCE = `Real examples for place, repeats, joints, fields, movers, openings, and groups:
- place (8 relations: on_top_of, next_to, between, inside, facing, at_edge_of, attached_by_hinge, attached_by_ball_joint):
  {"id":"cup","kind":"cylinder","name":"Cup","place":{"relation":"on_top_of","of":"tbl.top","offset":[0.4,0]},"radius":0.06,"height":0.18,"dynamic":true,"mass":0.25}
- place hanging_from: puts the part under another one and ties a rope of that length between them:
  {"id":"lamp","kind":"ball","name":"Lamp","place":{"relation":"hanging_from","of":"beam","length":1.5},"radius":0.2,"dynamic":true,"mass":1}
- repeats (7 kinds: row, stack, ring, grid, triangle, staircase, chain):
  {"kind":"row","id":"dom","count":5,"start":[0,0.72,0],"step":[0.55,0,0],"template":{"kind":"domino","name":"Domino","size":[0.18,1.42,0.86],"dynamic":true,"mass":0.45}}
  {"kind":"chain","id":"chain","name":"Chain link","from":"beam","to":"load","start":[0,3.9,0],"dir":[0,-1,0],"count":6,"linkLength":0.3}
  (a chain is solid pinned rods that collide; its last pin is start + dir*count*linkLength, so put the "to" part's surface there)
- links (a rope only pulls, may start slack and passes through objects; a spring pulls and pushes along the line between its ends):
  {"type":"rope","a":"crate","b":"beam","pointA":[0,1.2,0],"pointB":[0,4,0],"length":2.8}
  {"type":"spring","a":"cart","b":"wall","stiffness":120,"damping":2,"restLength":1.0}   (N/m, N·s/m, m; leave out "restLength" to start at rest)
- joints (types: "hinge" with axis, "slider" with axis, "spherical", "fixed"; "a" is the moving part, "b" the base, "pivot" and "axis" are in world directions):
  {"type":"hinge","a":"gate","b":"post","pivot":[0,0.9,-1.0],"axis":[0,1,0]}
  {"type":"spherical","a":"bob","b":"beam","pivot":[0,4.0,0]}
  {"type":"hinge","a":"gate","b":"post","pivot":[0,0.9,-1.0],"axis":[0,1,0],"limits":[0,90],"motor":{"speed":1.5,"maxTorque":40}}
  {"type":"slider","a":"lift","b":"shaft","pivot":[0,1,0],"axis":[0,1,0],"limits":[0,2],"motor":{"speed":0.8,"maxForce":300}}
  {"type":"fixed","a":"shelf","b":"wall","pivot":[0,1.5,0],"breakForce":400,"breakTorque":150}
  ("breakForce" in N works on ropes, springs, chains and every joint, "breakTorque" in N·m on joints. Loads are averaged over 1/60 s, so a hit of J N·s counts as 60 J. A limit must exceed the resting load, mass * 9.81.)
  (limits: degrees for a hinge, metres for a slider, counted from the starting pose, which must lie inside; motor speed: rad/s or m/s)
- water (a box volume that lifts, slows and carries things; no waves, splashes or pouring):
  {"id":"pool","name":"Pool","center":[2,0.6,0],"size":[4,1.2,3],"density":1000,"current":[0.4,0,0],"tank":true}
  ("tank" adds the walls around it. A part floats when its density is below the water's: give parts "density" in kg/m³ instead of "mass", for example wood 600, plastic 950, ice 917, stone 2600, steel 7800.)
- surfaces (one per part):
  {"part":"belt","type":"conveyor","speed":1.5,"direction":"+x"}   (a fixed part; carries what rests on it; direction is in the part's own frame)
  {"part":"pad","type":"bouncy","launchSpeed":6}   (throws off whatever lands on it at 6 m/s; or "restitution":0.9 for an ordinary strong bounce)
  {"part":"rink","type":"icy","friction":0.02}
  {"part":"wall","type":"sticky","strength":40}   (holds touching parts with 40 N)
- magnets (pull or push every loose part within "range", or only the listed ones; negative strength pushes away):
  {"id":"magnet","part":"coil","strength":20,"range":3,"falloff":"inverse_square|linear|constant","only":["steel_ball"]}   (strength in N: at 1 m for inverse_square, at the centre otherwise; use "center":[x,y,z] instead of "part" for a free point)
- triggers (what happens when a button is touched, a zone is entered, a time passes or a rope breaks):
  {"id":"button","name":"Button","when":{"touch":"button_part","by":"ball"},"mode":"once","do":[{"action":"open","target":"gate_slider"},{"action":"release","target":"boulder"}]}
  {"when":{"zone":{"center":[3,0.5,0],"size":[1,1,2]}},"mode":"toggle","do":[{"action":"toggle","target":"fan_field"}]}
  {"when":{"time":1.5},"do":[{"action":"break","target":"rope"}]}
  ("by" is optional; actions: on, off, toggle for a motor joint, field, mover, water, surface or magnet; open = on; break for a joint or rope; release for a dynamic part, which is held still until then. Start a gate's motor with "on":false. "mode":"toggle" acts on every new touch.)
- fields (acceleration field — MUST include "center", "size", and "acceleration"):
  {"type":"acceleration","center":[0,2.0,0],"size":[6.0,4.0,6.0],"acceleration":[0,0,4.5]}
- movers (types: "patrol" or "follow"; body must be dynamic:true):
  {"type":"patrol","body":"barrier","axis":"z","origin":0,"amplitude":1.8,"frequency":0.45,"phase":0,"limit":45}
- openings (kinds: doorway, opening, arch, tunnel, hoop, pocket, goal, container; MUST list supporting part IDs in "deps"):
  {"id":"door","name":"Doorway","kind":"doorway","axis":0,"plane":0,"xMin":-0.2,"xMax":0.2,"yMin":0,"yMax":2.2,"zMin":-1.0,"zMax":1.0,"deps":["wall_l","wall_r"]}
- groups (built-in reusable assemblies): room, seesaw, pendulum, windmill, table, hoop, goal_frame, trampoline.`

export const LOCAL_MODEL_SYSTEM_PROMPT = `You write valid afterimage-scene v1 JSON for a 3D rigid-body physics simulator (Rapier3D).
Output ONLY a single JSON object.
CRITICAL RULES:
- Include EVERY requested object with its EXACT requested count, size, distance, and spatial placement.
- NEVER add an explicitly excluded object (e.g. if "no goalkeeper", include ZERO goalkeepers).
- Keep the user's goal sentence VERBATIM in "goal". NEVER silently rewrite or weaken it. Whenever the user's wording needs explicit physics conditions (e.g. exact counts, off a support, onto floor, causal domino chain, multi-condition goals), include "goal_checks" alongside the verbatim "goal".
- Declare every assumed size or default in "assumptions".
- All dynamic parts must be non-overlapping and settled at rest on a support (passes Rapier preflight and a 2-second zero-launch settle check).

Root schema:
{
  "format": "afterimage-scene",
  "version": 1,
  "name": "<short title>",
  "gravity": 9.81,
  "actor": "<part id of dynamic launch object>",
  "goal": "<verbatim user goal sentence>",
  "goal_checks": [ ... ],
  "claims": [ ... ],
  "assumptions": ["<list every assumed size or default>"],
  "parts": [
    {"id":"...", "kind":"ball|box|cylinder|cone|ramp|domino", "name":"...", "pos":[x,y,z], "rot":[rx,ry,rz], "size":[sx,sy,sz], "radius":0.4, "height":1.0, "dynamic":true, "mass":2.0, "friction":0.4, "bounce":0.4, "color":"#df3e36"}
  ],
  "repeats": [],
  "groups": [],
  "openings": [],
  "joints": [],
  "links": [],
  "water": [],
  "surfaces": [],
  "magnets": [],
  "triggers": [],
  "fields": [],
  "movers": []
}

${GOAL_CHECKS_REFERENCE}

${CLAIMS_REFERENCE}

${MECHANISMS_REFERENCE}`

const THREE_EXAMPLES = ['ramp_stack', 'basketball_hoop', 'pendulum_dominoes']
  .map(id => HANDWRITTEN_SCENES.find(s => s.id === id))
  .filter(Boolean)

// Ready-to-copy prompt for ANY external AI assistant (works today, zero download!)
export function buildAiAssistantPrompt(userPrompt) {
  const examplesBlock = THREE_EXAMPLES.map((ex, i) =>
    `### Example ${i + 1}: "${ex.prompt}"\n\`\`\`json\n${JSON.stringify(ex.spec, null, 2)}\n\`\`\``,
  ).join('\n\n')
  const trimmed = String(userPrompt || '').trim()
  return `${LOCAL_MODEL_SYSTEM_PROMPT}

Supported beyond rigid bodies: water to float or sink in, currents, ropes, chains, springs, motors, joints that break, conveyor belts, launch pads, ice, sticky surfaces, magnets, wind, buttons and timers. Use them.
If the request needs something else (splashes/waves/pouring, cloth/soft-body, shattering or cutting solid objects, fire/melting, or robot arms/forklifts/drones), reply ONLY with:
{"refused": true, "reason": "<which feature is unsupported, and the closest supported one>"}

${examplesBlock}

---
Now write the \`afterimage-scene\` v1 JSON for this user request (keep every requested object, count, exclusion, placement, and verbatim goal faithful; reply with JSON only so it can be pasted directly into Afterimage):

"${trimmed || 'Describe your scene and goal here.'}"`
}

export function buildAiRepairPrompt(userPrompt, currentJson, errorMessage) {
  return `The \`afterimage-scene\` v1 JSON below failed Afterimage's compiler / physics / verification check.

Original user request:
"${String(userPrompt || '').trim()}"

Error(s) to fix:
${String(errorMessage || 'Unknown error').trim()}

Current JSON:
\`\`\`json
${String(currentJson || '').trim()}
\`\`\`

${GOAL_CHECKS_REFERENCE}

${CLAIMS_REFERENCE}

${MECHANISMS_REFERENCE}

Fix the named part(s), overlap, settle failure, goal_checks, or missing/failed claims while keeping every requested object, count, exclusion, placement, and the user's verbatim "goal" faithful. Reply with the complete repaired \`afterimage-scene\` v1 JSON object only.`
}

// Extract a JSON object from what AI assistants actually return:
// raw JSON, fenced ```json ... ``` blocks, prose before/after JSON, or {"refused": true, "reason": "..."}.
export function extractAssistantPayload(raw) {
  const txt = String(raw || '').trim()
  if (!txt) return null
  // 1. Fenced code block anywhere in the reply
  const fenceMatch = txt.match(/```(?:json)?\s*([\s\S]*?)```/i)
  const candidates = []
  if (fenceMatch) candidates.push(fenceMatch[1].trim())
  candidates.push(txt)

  for (const body of candidates) {
    // Try direct parse first
    if (body.startsWith('{') && body.endsWith('}')) {
      try {
        const parsed = JSON.parse(body)
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
          return { parsed, jsonText: body }
        }
      } catch {}
    }
    // Balanced brace scan for JSON embedded inside prose before/after
    for (let start = body.indexOf('{'); start >= 0; start = body.indexOf('{', start + 1)) {
      let depth = 0, inStr = false, esc = false
      for (let i = start; i < body.length; i++) {
        const ch = body[i]
        if (inStr) {
          if (esc) esc = false
          else if (ch === '\\') esc = true
          else if (ch === '"') inStr = false
        } else {
          if (ch === '"') inStr = true
          else if (ch === '{') depth++
          else if (ch === '}') {
            depth--
            if (depth === 0) {
              const slice = body.slice(start, i + 1)
              try {
                const parsed = JSON.parse(slice)
                if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
                  return { parsed, jsonText: slice }
                }
              } catch {}
              break
            }
          }
        }
      }
    }
  }
  return null
}

function extractJsonObject(raw) {
  const found = extractAssistantPayload(raw)
  if (!found) throw Error('Model response did not contain a valid JSON object.')
  return found.parsed
}

export function checkCompiledAgainstRequirements(reqs, compiled, rawPrompt) {
  const misses = []
  const items = compiled.world?.items || []
  const openings = compiled.world?.context?.extensions?.apertures || []
  const sys = compiled.world?.systems || { joints: [], fields: [], agents: [] }

  // 1. Check required objects & counts from Step 1
  for (const obj of reqs.objects || []) {
    const nm = String(obj.name || '').trim()
    if (!nm) continue
    const want = Math.max(1, Number(obj.count) || 1)
    const tok = nm.toLowerCase().replace(/s$/, '')
    const re = new RegExp(tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i')
    if (obj.kind === 'opening') {
      const found = openings.filter(a => re.test(a.name || '') || re.test(a.kind || '')).length
      if (found < want) misses.push(`Missing opening "${nm}": needed ${want}, found ${found}.`)
    } else if (obj.kind === 'group') {
      const found = items.filter(o => re.test(o.name || '')).length + openings.filter(a => re.test(a.name || '') || re.test(a.kind || '')).length
      if (found < 1 && !(sys.joints?.length)) misses.push(`Missing group/mechanism "${nm}".`)
    } else {
      const found = items.filter(o => re.test(o.name || '') || (obj.kind && o.kind.toLowerCase() === obj.kind.toLowerCase())).length
      if (found < want) misses.push(`Missing "${nm}": needed ${want}, found ${found}.`)
    }
  }

  // 2. Check excluded objects from Step 1 ("no goalkeeper")
  for (const ex of reqs.excluded || []) {
    const tok = String(ex || '').trim().toLowerCase().replace(/s$/, '')
    if (!tok) continue
    const re = new RegExp(tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i')
    const present = items.filter(o => re.test(o.name || ''))
    if (present.length) misses.push(`Excluded "${ex}" must NOT be present, but found: ${present.map(o => o.name).join(', ')}.`)
  }

  // 3. Check gravity
  if (Number.isFinite(reqs.gravity) && Math.abs((compiled.world?.gravity ?? 9.81) - reqs.gravity) > 0.35) {
    misses.push(`Gravity mismatch: requested ${reqs.gravity} m/s², built ${compiled.world?.gravity} m/s².`)
  }

  // 4. Check verbatim user goal
  const { goalText } = splitPromptSentences(rawPrompt)
  const expectedGoal = (reqs.user_goal || goalText || '').trim()
  if (expectedGoal && !goalsMatch(expectedGoal, compiled.goal)) {
    misses.push(`Goal changed: user asked "${expectedGoal}", but scene used "${compiled.goal}". Keep the user's goal verbatim or make every referenced object exist.`)
  }

  return misses
}

// Writer 4: Two-step schema-constrained local small-model writer.
//   Step 1: List structured requirements (using REQUIREMENTS_JSON_SCHEMA)
//   Step 2: Write afterimage-scene v1 JSON (using SCENE_JSON_SCHEMA)
//   Verify: compile + Rapier preflight + 2 s settle + requirement checklist, with up to 3 repair rounds!
export function createLocalModelWriter(completeFn, { name = 'local-llm-2step', maxRepairs = 3 } = {}) {
  return {
    name,
    async generate(prompt, opts = {}) {
      // --- Step 1: Extract structured requirements from the sentence ---
      const reqMessages = [
        { role: 'system', content: REQUIREMENTS_SYSTEM_PROMPT },
        { role: 'user', content: String(prompt) },
      ]
      let reqs = { refused: false, reason: '', objects: [], excluded: [], gravity: 9.81, relations: [], user_goal: splitPromptSentences(prompt).goalText }
      try {
        const rawReq = await completeFn(reqMessages, { stage: 'requirements', attempt: 0, prompt, schema: REQUIREMENTS_JSON_SCHEMA })
        const parsedReq = typeof rawReq === 'string' ? extractJsonObject(rawReq) : rawReq
        if (parsedReq?.refused) {
          return { ok: false, refused: true, reason: String(parsedReq.reason || 'Unsupported physics.'), requirements: parsedReq, repairs: 0, assumptions: [] }
        }
        if (parsedReq && typeof parsedReq === 'object') reqs = { ...reqs, ...parsedReq }
      } catch (err) {
        return { ok: false, refused: false, reason: 'Requirement-extraction error: ' + err.message, repairs: 0, assumptions: [] }
      }

      // --- Step 2: Generate afterimage-scene v1 JSON & run up to maxRepairs rounds ---
      const sceneMessages = [
        { role: 'system', content: LOCAL_MODEL_SYSTEM_PROMPT },
        {
          role: 'user',
          content: `User request:\n"${String(prompt)}"\n\nVerified requirement checklist from Step 1 (satisfy EVERY item):\n${JSON.stringify(reqs, null, 2)}\n\nReturn ONLY the complete afterimage-scene v1 JSON object.`,
        },
      ]
      let lastError = ''
      let lastSpec = null
      for (let attempt = 0; attempt <= maxRepairs; attempt++) {
        let raw
        try {
          raw = await completeFn(sceneMessages, { stage: 'scene', attempt, prompt, requirements: reqs, schema: SCENE_JSON_SCHEMA })
        } catch (err) {
          return { ok: false, refused: false, reason: 'Model backend error: ' + err.message, requirements: reqs, repairs: attempt, assumptions: [] }
        }
        sceneMessages.push({ role: 'assistant', content: typeof raw === 'string' ? raw : JSON.stringify(raw) })
        let parsed
        try {
          parsed = typeof raw === 'string' ? extractJsonObject(raw) : raw
        } catch (err) {
          lastError = 'JSON parse error: ' + err.message
          sceneMessages.push({ role: 'user', content: `Repair needed (attempt ${attempt + 1}/${maxRepairs}): ${lastError}. Return ONLY valid JSON.` })
          continue
        }
        if (parsed?.refused) {
          return { ok: false, refused: true, reason: String(parsed.reason || 'Unsupported physics.'), requirements: reqs, repairs: attempt, assumptions: [] }
        }
        lastSpec = parsed
        try {
          const compiled = compileScene(parsed, { runSettle: false, runRapierPreflight: false })
          const rapierIssues = preflightRapier(compiled.world, { tol: 0.008 })
          if (rapierIssues.length) {
            const top = rapierIssues[0]
            throw Error(`Collision preflight overlap: "${top.a}" overlaps "${top.b}" by ${(top.depth * 100).toFixed(1)} cm. Separate them or use a spatial relation.`)
          }
          const settleIssues = runSettleTest(compiled.world, { expectMotionIds: compiled.expectMotionIds })
          if (settleIssues.length) {
            throw Error(`2 s settle check failed: ${settleIssues.map(i => i.fix).join(' | ')}`)
          }
          const reqMisses = checkCompiledAgainstRequirements(reqs, compiled, prompt)
          if (reqMisses.length) {
            throw Error(`Requirement checklist misses: ${reqMisses.join(' | ')}`)
          }
          return {
            ok: true, refused: false, spec: parsed, requirements: reqs,
            ...compiled,
            assumptions: compiled.assumptions || [],
            repairs: attempt,
          }
        } catch (err) {
          lastError = err.message
          if (attempt < maxRepairs) {
            sceneMessages.push({ role: 'user', content: `Verification failed: ${lastError}\nFix the named part(s) or requirement miss and return the complete repaired afterimage-scene v1 JSON.` })
          }
        }
      }
      return { ok: false, refused: false, reason: `Failed after ${maxRepairs} repair rounds: ${lastError}`, spec: lastSpec, requirements: reqs, repairs: maxRepairs, assumptions: [] }
    },
  }
}

// Helper to connect createLocalModelWriter to an existing local Ollama server using Ollama's JSON Schema structured output (`format: schema`).
// Default model is Apache-2.0 `qwen3.5:2b` (or `qwen3.5:4b`). Never downloads anything automatically.
export function createOllamaCompleteFn({ model = 'qwen3.5:2b', url = 'http://127.0.0.1:11434/api/chat' } = {}) {
  return async (messages, opts = {}) => {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        messages,
        stream: false,
        format: opts.schema || 'json',
        options: { temperature: 0.1 },
      }),
    })
    if (!res.ok) throw Error(`Ollama HTTP ${res.status}`)
    const data = await res.json()
    return data?.message?.content || ''
  }
}
