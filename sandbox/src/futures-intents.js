// Deterministic, inspectable conversational follow-up interpreter for Afterimage Futures.
// Zero remote LLM calls. Every interpretation maps to explicit, editable chips or an honest refusal.
// Never silently drops negations ("without", "avoid", "never", "don't").

import { vocabulary } from './language.js'
import { compileScenario } from './scenario.js'
import { emptySystems } from './systems.js'

const clean = s => String(s || '').trim().replace(/\s+/g, ' ')
const lower = s => clean(s).toLowerCase().replace(/[’]/g, "'")

const NEGATION_RE = /\b(without|avoid(?:ing)?|never|don't|do not|not touch(?:ing)?|not hit(?:ting)?|stay clear of|steer clear of|miss(?:ing)?)\b/i

function resolveObject(world, phrase, assets) {
  const resolve = vocabulary(world, assets)
  const raw = clean(phrase).replace(/^(?:the|a|an)\s+/i, '').replace(/[.?!]+$/, '')
  if (!raw) throw Error('Name an object from the scene.')
  // Try direct vocabulary lookup first
  try {
    const idx = resolve(raw)
    if (Number.isInteger(idx) && world.items[idx]) return { index: idx, item: world.items[idx] }
  } catch (e) {
    if (e.message.startsWith('Which')) throw e
  }
  // Support semantic aliases ("target", "obstacle") if uniquely identifiable by name or current goal
  const normRaw = raw.toLowerCase()
  if (normRaw === 'target' || normRaw === 'goal') {
    const hits = world.items.map((o, i) => ({ o, i })).filter(({ o }) => /target|goal|bowl|dish|bumper|bucket|cup|hoop/i.test(o.name))
    if (hits.length === 1) return { index: hits[0].i, item: hits[0].o }
  }
  if (normRaw === 'obstacle' || normRaw === 'blocker') {
    const hits = world.items.map((o, i) => ({ o, i })).filter(({ o }) => /obstacle|wall|mug|cup|barrier|pillar|block/i.test(o.name))
    if (hits.length === 1) return { index: hits[0].i, item: hits[0].o }
  }
  throw Error(`I could not find "${raw}" in this scene. Available objects: ${world.items.slice(0, 8).map(o => o.name).join(', ')}.`)
}

function parseDistanceMeters(numStr, unitStr) {
  const n = Number(numStr)
  if (!Number.isFinite(n) || n <= 0) throw Error('Use a positive distance.')
  const u = (unitStr || 'm').toLowerCase()
  if (u.startsWith('mm') || u.startsWith('milli')) return n / 1000
  if (u.startsWith('c')) return n / 100
  return n
}

function directionToVector(dirWord) {
  const d = dirWord.toLowerCase().trim()
  // Right-handed Y-up: +X forward/right-along-launch, +Z right/screen-front depending on view,
  // consistent with editor's X/Y/Z axes: left/right -> +/-Z (lateral to +X launch), forward/back -> +/-X, up/down -> +/-Y.
  // Also support explicit +x/-x/+y/-y/+z/-z!
  const map = {
    right: [0, 0, 1],
    left: [0, 0, -1],
    forward: [1, 0, 0],
    ahead: [1, 0, 0],
    closer: [-1, 0, 0],
    back: [-1, 0, 0],
    backward: [-1, 0, 0],
    up: [0, 1, 0],
    higher: [0, 1, 0],
    down: [0, -1, 0],
    lower: [0, -1, 0],
    '+x': [1, 0, 0], '-x': [-1, 0, 0],
    '+y': [0, 1, 0], '-y': [0, -1, 0],
    '+z': [0, 0, 1], '-z': [0, 0, -1],
  }
  return map[d] || null
}

function parseMultiplier(phrase) {
  const p = phrase.toLowerCase().trim()
  if (/^(?:twice|double|2x|2\s*times)$/.test(p)) return 2
  if (/^(?:triple|3x|3\s*times)$/.test(p)) return 3
  if (/^(?:half|0\.5x|half as)$/.test(p)) return 0.5
  if (/^(?:quarter|0\.25x)$/.test(p)) return 0.25
  const m = p.match(/^(\d*\.?\d+)\s*(?:x|times)$/)
  if (m) return Number(m[1])
  return null
}

function goalHasAvoidRule(goal) {
  return Boolean(goal?.rules?.some(r => ['avoid', 'avoidAll', 'avoidAperture'].includes(r.kind)))
}

// Generate live contextual prompt suggestions grounded in actual scene objects and state.
export function buildPromptSuggestions(world, { actorIndex = 0, hasResults = false, hasEdit = false, goalText = '' } = {}) {
  if (!world?.items?.length) return []
  const items = world.items
  const actor = items[actorIndex] || items.find(o => o.dynamic) || items[0]
  const others = items.filter(o => o !== actor)
  const target = others.find(o => o.cavity) || others.find(o => /bowl|dish|target|goal|bumper|bucket/i.test(o.name)) || others.find(o => o.dynamic) || others[0]
  const obstacle = others.find(o => o !== target && /mug|cup|obstacle|wall|barrier|pillar|block/i.test(o.name)) || others.find(o => o !== target)
  const out = []

  if (!hasResults) {
    out.push({ label: 'What could happen?', text: 'What could happen?', kind: 'explore' })
    if (target) {
      const verb = target.cavity ? `Get the ${actor.name.toLowerCase()} into the ${target.name.toLowerCase()}` : `Hit the ${target.name.toLowerCase()}`
      const withAvoid = obstacle ? `${verb} without touching the ${obstacle.name.toLowerCase()}` : verb
      out.push({ label: withAvoid, text: withAvoid, kind: 'goal' })
    }
  } else {
    out.push({ label: 'Different route', text: 'Show me a different route', kind: 'different_route' })
    if (obstacle) {
      out.push({ label: `Move ${obstacle.name} 8 cm right`, text: `What if I moved the ${obstacle.name.toLowerCase()} 8 cm to the right?`, kind: 'what_if' })
    }
    if (target && target.dynamic) {
      out.push({ label: `${target.name} 2× heavier`, text: `What if the ${target.name.toLowerCase()} were twice as heavy?`, kind: 'what_if' })
    } else if (actor) {
      out.push({ label: `${actor.name} 2× heavier`, text: `What if the ${actor.name.toLowerCase()} were twice as heavy?`, kind: 'what_if' })
    }
    out.push({ label: 'Smallest failure change', text: 'What is the smallest change that makes this fail?', kind: 'flip_search' })
    if (hasEdit) {
      out.push({ label: 'Find a way that survives', text: 'Find a way that survives the change', kind: 'replan' })
    }
    out.push({ label: 'How certain are you?', text: 'How certain are you that this would actually work?', kind: 'uncertainty' })
  }
  return out
}

// Parse any conversational prompt into a structured, inspectable intent.
export function interpretFollowUp(rawText, { world, actorIndex = 0, assets = new Map(), activeGoalText = '', currentTick = 0, _noCompound = false } = {}) {
  const text = clean(rawText)
  const lc = lower(text).replace(/[.?!]+$/, '')
  const suggestions = buildPromptSuggestions(world, { actorIndex, hasResults: Boolean(activeGoalText), goalText: activeGoalText })

  if (!text) {
    return {
      ok: false,
      kind: 'empty',
      reason: 'Type a goal, a "What if..." change, or ask what could happen.',
      suggestions,
    }
  }

  // 1. Open-ended exploration ("What could happen?")
  if (/^(?:what could happen|what might happen|what happens|show me what could happen|explore(?: all)?(?: futures| outcomes| possibilities)?|show(?: all)? possibilities)$/.test(lc)) {
    return {
      ok: true,
      kind: 'explore',
      rawText: text,
      chips: [
        { key: 'Intent', value: 'Open exploration' },
        { key: 'Budget', value: '256+ seeded launches' },
        { key: 'View', value: 'Distinct mechanism clusters' },
      ],
      summary: 'Explore 256+ seeded launches and cluster meaningfully different physical outcomes.',
    }
  }

  // 2. Alternative route / mechanism ("Show me a different route")
  if (/^(?:show(?: me)? |find )?(?:a |an )?(?:different|another|other|alternative|second|new|bank|ricochet|indirect)\s+(?:route|way|path|solution|shot|trajectory)(?:\s+(?:that works|to do (?:it|this)))?$/.test(lc)) {
    return {
      ok: true,
      kind: 'different_route',
      rawText: text,
      chips: [
        { key: 'Intent', value: 'Structurally different route' },
        { key: 'Criterion', value: 'Distinct contact order or separated trajectory basin' },
      ],
      summary: 'Select or search for a passing future that uses a different physical contact sequence or path.',
    }
  }

  // 3. Replan to survive a change ("Find a way that survives the change" / "Find another way that still works")
  if (/^(?:find (?:a|another) way (?:that )?(?:survives(?:\s+(?:the|this)\s+(?:change|edit))?|still works)|replan(?:\s+for this|\s+here)?|find a (?:safer|robust|surviving) (?:way|route|launch)|adapt to (?:this|the) change)$/.test(lc)) {
    return {
      ok: true,
      kind: 'replan',
      rawText: text,
      chips: [
        { key: 'Intent', value: 'Replan for active change' },
        { key: 'Goal', value: activeGoalText || '(current goal)' },
      ],
      summary: 'Search for a launch that meets the goal in the modified world (and check survival across variants).',
    }
  }

  // 3b. Multi-push planner ("Plan several pushes", "Plan 3 pushes", "Use multiple pushes")
  const multiPushMatch = lc.match(/^(?:plan|find|try|use)\s+(?:a\s+)?(?:(\d)\s+pushes|several pushes|multiple pushes|multi[- ]push(?:\s+plan)?)$/)
  if (multiPushMatch) {
    const maxPushes = Math.max(2, Math.min(5, Number(multiPushMatch[1]) || 3))
    return {
      ok: true,
      kind: 'multi_push',
      maxPushes,
      rawText: text,
      chips: [
        { key: 'Intent', value: `Multi-push planner (up to ${maxPushes} pushes)` },
        { key: 'Goal', value: activeGoalText || '(current goal)' },
      ],
      summary: `Search for a verified sequence of up to ${maxPushes} timed pushes to achieve the goal.`,
    }
  }

  // 3c. Continuous physics discovery ("Discover unknown physics", "Fit physics from recording")
  if (/^(?:discover (?:unknown |hidden )?physics|fit physics(?: from recording)?|infer (?:hidden |unknown )?(?:forces|physics))$/.test(lc)) {
    return {
      ok: true,
      kind: 'discover_physics',
      rawText: text,
      chips: [
        { key: 'Intent', value: 'Continuous physics discovery' },
        { key: 'Method', value: 'Fit 3D force, drag, bounce & friction + identifiability ensemble' },
      ],
      summary: 'Fit continuous physical parameters (wind/tilt/lift, drag, bounce, friction) to uploaded observations.',
    }
  }

  // 3d. Open Live What-If Lab / Parameter Scrubber
  if (/^(?:open (?:the )?what[- ]if lab|what[- ]if lab|open sliders|sweep parameters|live what[- ]if)$/.test(lc)) {
    return {
      ok: true,
      kind: 'open_lab',
      rawText: text,
      chips: [{ key: 'Intent', value: 'Interactive What-If Lab' }],
      summary: 'Open interactive parameter sliders with live 3D trajectory preview and stability sweep.',
    }
  }

  // 4. Smallest change that makes it fail ("What is the smallest change that makes this fail?")
  if (/^(?:what(?:'s| is) the smallest change that makes this fail|smallest change to fail|how (?:could|does) this fail|find (?:the )?(?:failure|flip) (?:point|boundary)|when does this (?:fail|break)|how fragile is this)$/.test(lc)) {
    return {
      ok: true,
      kind: 'flip_search',
      rawText: text,
      chips: [
        { key: 'Intent', value: 'Sensitivity & failure boundary' },
        { key: 'Verification', value: 'Binary search + 120/240/480 Hz check' },
      ],
      summary: 'Sweep position, friction, bounce, mass, and gravity to locate the smallest change that flips the outcome.',
    }
  }

  // 5. Epistemic / Uncertainty interrogation ("How certain are you that this would actually work?")
  if (/^(?:how certain are you|how confident are you|how sure are you|will this (?:actually|really) work|what (?:assumptions|uncertainties) matter|what (?:observation|test|recording) would help|check uncertainty|check confidence)/.test(lc)) {
    return {
      ok: true,
      kind: 'uncertainty',
      rawText: text,
      chips: [
        { key: 'Intent', value: 'Decision-relevant uncertainty check' },
        { key: 'Method', value: 'Test action across plausible physics variants + suggest revealing test' },
      ],
      summary: 'Evaluate this action across plausible rebound, friction, drag, and hidden-force variants and propose one revealing observation.',
    }
  }

  // 6a-0. Compound multi-clause pre-run edits: "What if I moved the bowl 30 cm right and made the ball bouncier?"
  if (!_noCompound && !/\b(?:swap|without|via|through|hit|finish|knock|get\s+the)\b/.test(lc) && /\s+and\s+/.test(lc)) {
    const parts = text.replace(/^what if\s+(?:i\s+|we\s+)?/i, '').split(/\s+and\s+(?:also\s+)?/i).map(s => s.trim()).filter(Boolean)
    if (parts.length >= 2 && parts.length <= 4) {
      const parsedParts = []
      let curWorld = world
      let allOk = true
      for (const part of parts) {
        const sub = interpretFollowUp(part, { world: curWorld, actorIndex, assets, activeGoalText, currentTick, _noCompound: true })
        if (!sub.ok || sub.kind !== 'what_if' || sub.editPlan?.editKind !== 'pre_run_edit') {
          allOk = false
          break
        }
        parsedParts.push(sub)
        curWorld = sub.editPlan.apply(curWorld)
      }
      if (allOk && parsedParts.length >= 2) {
        const summary = parsedParts.map(p => p.editPlan.summary).join(' + ')
        return {
          ok: true,
          kind: 'what_if',
          rawText: text,
          editPlan: {
            editKind: 'pre_run_edit',
            effectiveTick: 0,
            targetId: parsedParts[0].editPlan.targetId,
            targetName: parsedParts.map(p => p.editPlan.targetName).join(' & '),
            param: 'compound',
            summary,
            apply(w) {
              let next = structuredClone(w)
              for (const p of parsedParts) next = p.editPlan.apply(next)
              return next
            },
          },
          chips: [
            { key: 'Edit', value: `Compound (${parsedParts.length} changes @ t = 0)` },
            ...parsedParts.map((p, i) => ({ key: `Change ${i + 1}`, value: p.editPlan.summary })),
          ],
          summary,
        }
      }
    }
  }

  // 6a. Live mid-run intervention ("push/nudge <obj> <speed> m/s <dir> [at <t> s]")
  const liveMatch = lc.match(/^(?:what if (?:i |we )?)?(?:push|nudge|kick|tap|impulse)\s+(?:the\s+)?(.+?)\s+(?:by\s+)?(\d*\.?\d+)\s*(?:m\/s|ms)\s+(left|right|forward|back|backward|up|down|[+-][xyz])(?:\s+at\s+(\d*\.?\d+)\s*(?:s|sec|seconds?))?$/)
  if (liveMatch) {
    try {
      const target = resolveObject(world, liveMatch[1], assets)
      if (!target.item.dynamic) {
        return { ok: false, kind: 'unsupported', reason: `${target.item.name} is fixed and cannot receive a mid-run impulse.`, suggestions }
      }
      const speed = Number(liveMatch[2])
      const dir = directionToVector(liveMatch[3])
      if (!(speed > 0 && speed <= 30) || !dir) throw Error('Give a push speed between 0 and 30 m/s and a valid direction.')
      const timeSec = liveMatch[4] !== undefined ? Number(liveMatch[4]) : currentTick / 120
      const tick = Math.max(1, Math.round(timeSec * 120))
      const dv = dir.map(v => Number((v * speed).toFixed(3)))
      const summary = `Live impulse on ${target.item.name}: ${speed} m/s ${liveMatch[3]} at ${(tick / 120).toFixed(2)} s`
      return {
        ok: true,
        kind: 'what_if',
        rawText: text,
        editPlan: {
          editKind: 'live_intervention',
          effectiveTick: tick,
          targetIndex: target.index,
          targetId: target.item.id,
          targetName: target.item.name,
          dv,
          summary,
          apply: w => structuredClone(w), // World geometry unchanged; impulse applied at exact forkTick!
        },
        chips: [
          { key: 'Type', value: 'Live intervention (preserves past)' },
          { key: 'Body', value: target.item.name },
          { key: 'Impulse Δv', value: `${speed} m/s ${liveMatch[3]}` },
          { key: 'At time', value: `${(tick / 120).toFixed(2)} s (tick ${tick})` },
        ],
        summary,
      }
    } catch (e) {
      return { ok: false, kind: 'unsupported', reason: e.message, suggestions }
    }
  }

  // 6b. Pre-run "What if..." edits:
  //   - Move object: "What if I moved the mug 8 cm to the right?" / "Move mug 10 cm left"
  const moveMatch = lc.match(/^(?:what if (?:i |we )?)?(?:move|moved|shift|shifted|slide|slid)\s+(?:the\s+)?(.+?)\s+(?:by\s+)?(\d*\.?\d+)\s*(mm|millimet(?:er|re)s?|cm|centimet(?:er|re)s?|m|met(?:er|re)s?)\s+(?:to\s+the\s+)?(left|right|forward|ahead|back|backward|closer|up|higher|down|lower|[+-][xyz])$/)
  if (moveMatch) {
    try {
      const target = resolveObject(world, moveMatch[1], assets)
      const distM = parseDistanceMeters(moveMatch[2], moveMatch[3])
      const dir = directionToVector(moveMatch[4])
      if (!dir) throw Error(`Unsupported direction "${moveMatch[4]}".`)
      const delta = dir.map(v => Number((v * distM).toFixed(4)))
      const before = [...target.item.pos]
      const after = before.map((v, k) => Number((v + delta[k]).toFixed(4)))
      const summary = `Move ${target.item.name} ${(distM * 100).toFixed(1)} cm ${moveMatch[4]}`
      return {
        ok: true,
        kind: 'what_if',
        rawText: text,
        editPlan: {
          editKind: 'pre_run_edit',
          effectiveTick: 0,
          targetIndex: target.index,
          targetId: target.item.id,
          targetName: target.item.name,
          param: 'position',
          before,
          after,
          unit: 'm',
          summary,
          apply(w) {
            const next = structuredClone(w)
            const obj = next.items.find(o => o.id === target.item.id)
            if (obj) obj.pos = [...after]
            return next
          },
        },
        chips: [
          { key: 'Edit', value: 'Pre-run geometry change (t = 0)' },
          { key: 'Object', value: target.item.name },
          { key: 'Offset', value: `${(distM * 100).toFixed(1)} cm ${moveMatch[4]}` },
        ],
        summary,
      }
    } catch (e) {
      return { ok: false, kind: 'unsupported', reason: e.message, suggestions }
    }
  }

  //   - Mass change: "What if the target were twice as heavy?" / "Make mug 3x heavier" / "Set bowl mass to 5 kg"
  const massMultMatch = lc.match(/^(?:what if |suppose |make )?(?:the\s+)?(.+?)\s+(?:were|was|is|be)?\s*(twice|double|triple|half|quarter|\d*\.?\d+\s*(?:x|times))\s+(?:as\s+)?(heavy|heavier|light|lighter|massive)$/)
  const massSetMatch = lc.match(/^(?:what if |set |make )?(?:the\s+)?(.+?)(?:'s)?\s+(?:mass|weight)\s+(?:were|was|is|to|=)\s*(\d*\.?\d+)\s*(kg|g)$/)
  if (massMultMatch || massSetMatch) {
    try {
      const targetPhrase = massMultMatch ? massMultMatch[1] : massSetMatch[1]
      const target = resolveObject(world, targetPhrase, assets)
      const before = Number(target.item.mass)
      let after
      if (massMultMatch) {
        let mult = parseMultiplier(massMultMatch[2])
        if (/light/.test(massMultMatch[3]) && mult > 1) mult = 1 / mult
        after = Number(Math.max(0.001, Math.min(10000, before * mult)).toFixed(4))
      } else {
        const val = Number(massSetMatch[2])
        after = massSetMatch[3] === 'g' ? val / 1000 : val
        if (!(after > 0 && after <= 10000)) throw Error('Mass must be between 0.001 and 10,000 kg.')
      }
      const fixedNote = !target.item.dynamic ? ' (Note: object is fixed — enabling movable dynamic body)' : ''
      const summary = `${target.item.name} mass ${before.toFixed(2)} → ${after.toFixed(2)} kg${fixedNote}`
      return {
        ok: true,
        kind: 'what_if',
        rawText: text,
        editPlan: {
          editKind: 'pre_run_edit',
          effectiveTick: 0,
          targetIndex: target.index,
          targetId: target.item.id,
          targetName: target.item.name,
          param: 'mass',
          before,
          after,
          unit: 'kg',
          summary,
          apply(w) {
            const next = structuredClone(w)
            const obj = next.items.find(o => o.id === target.item.id)
            if (obj) obj.mass = after
            return next
          },
        },
        chips: [
          { key: 'Edit', value: 'Pre-run property change (t = 0)' },
          { key: 'Object', value: target.item.name },
          { key: 'Mass', value: `${before.toFixed(2)} → ${after.toFixed(2)} kg` },
        ],
        summary,
      }
    } catch (e) {
      return { ok: false, kind: 'unsupported', reason: e.message, suggestions }
    }
  }

  //   - Remove / Delete object: "Remove the mug" / "What if I removed the mug?"
  const removeMatch = lc.match(/^(?:what if (?:i |we )?)?(?:remove|removed|delete|deleted|take away)\s+(?:the\s+)?(.+?)$/)
  if (removeMatch) {
    try {
      const target = resolveObject(world, removeMatch[1], assets)
      if (target.index === actorIndex) throw Error(`Cannot remove the active launch actor "${target.item.name}".`)
      const summary = `Remove ${target.item.name}`
      return {
        ok: true,
        kind: 'what_if',
        rawText: text,
        editPlan: {
          editKind: 'pre_run_edit', effectiveTick: 0, targetIndex: target.index, targetId: target.item.id,
          targetName: target.item.name, param: 'remove', before: 'present', after: 'removed', summary,
          apply(w) { const next = structuredClone(w); next.items = next.items.filter(o => o.id !== target.item.id); return next },
        },
        chips: [{ key: 'Edit', value: 'Remove object (t = 0)' }, { key: 'Object', value: target.item.name }],
        summary,
      }
    } catch (e) {
      return { ok: false, kind: 'unsupported', reason: e.message, suggestions }
    }
  }

  //   - Swap positions of two objects: "Swap the mug and the coaster"
  const swapMatch = lc.match(/^(?:what if (?:i |we )?)?(?:swap|swapped|switch|switched)\s+(?:the\s+)?(.+?)\s+(?:and|with)\s+(?:the\s+)?(.+?)$/)
  if (swapMatch) {
    try {
      const a = resolveObject(world, swapMatch[1], assets)
      const b = resolveObject(world, swapMatch[2], assets)
      if (a.item.id === b.item.id) throw Error('Choose two different objects to swap.')
      const summary = `Swap ${a.item.name} and ${b.item.name}`
      return {
        ok: true,
        kind: 'what_if',
        rawText: text,
        editPlan: {
          editKind: 'pre_run_edit', effectiveTick: 0, targetId: a.item.id, targetName: `${a.item.name} ↔ ${b.item.name}`,
          param: 'swap', summary,
          apply(w) {
            const next = structuredClone(w)
            const oa = next.items.find(o => o.id === a.item.id)
            const ob = next.items.find(o => o.id === b.item.id)
            if (oa && ob) { const tmp = [...oa.pos]; oa.pos = [...ob.pos]; ob.pos = tmp }
            return next
          },
        },
        chips: [{ key: 'Edit', value: 'Swap positions (t = 0)' }, { key: 'Objects', value: `${a.item.name} ↔ ${b.item.name}` }],
        summary,
      }
    } catch (e) {
      return { ok: false, kind: 'unsupported', reason: e.message, suggestions }
    }
  }

  //   - Tilt / Rotate object: "Tilt the ramp 12 degrees" / "Rotate mug 30 degrees"
  const rotMatch = lc.match(/^(?:what if (?:i |we )?)?(tilt|tilted|rotate|rotated|turn|turned)\s+(?:the\s+)?(.+?)\s+(?:by\s+)?(-?\d*\.?\d+)\s*(?:deg|degrees?|°)$/)
  if (rotMatch) {
    try {
      const isTilt = /tilt/.test(rotMatch[1])
      const target = resolveObject(world, rotMatch[2], assets)
      const deg = Number(rotMatch[3])
      if (!(Math.abs(deg) > 0 && Math.abs(deg) <= 180)) throw Error('Rotation angle must be between -180° and 180°.')
      const axisIdx = isTilt ? 2 : 1
      const before = [...(target.item.rot || [0, 0, 0])]
      const after = [...before]
      after[axisIdx] = Number((after[axisIdx] + deg).toFixed(2))
      const summary = `${isTilt ? 'Tilt' : 'Rotate'} ${target.item.name} ${deg > 0 ? '+' : ''}${deg}°`
      return {
        ok: true,
        kind: 'what_if',
        rawText: text,
        editPlan: {
          editKind: 'pre_run_edit', effectiveTick: 0, targetIndex: target.index, targetId: target.item.id,
          targetName: target.item.name, param: 'rotation', before, after, unit: 'deg', summary,
          apply(w) { const next = structuredClone(w); const o = next.items.find(x => x.id === target.item.id); if (o) o.rot = [...after]; return next },
        },
        chips: [{ key: 'Edit', value: 'Pre-run rotation (t = 0)' }, { key: 'Object', value: target.item.name }, { key: 'Angle', value: `${deg > 0 ? '+' : ''}${deg}°` }],
        summary,
      }
    } catch (e) {
      return { ok: false, kind: 'unsupported', reason: e.message, suggestions }
    }
  }

  //   - Add wind / lateral acceleration field: "Add 1.8 m/s² crosswind" / "What if there were a 2 m/s² wind to the left?"
  const windMatch = lc.match(/^(?:what if (?:there (?:were|was|is) )?)?(?:add\s+)?(?:a\s+)?(-?\d*\.?\d+)\s*(?:m\/s(?:\^?2|²)?)\s+(crosswind|side\s*wind|headwind|tailwind|wind)(?:\s+(?:to\s+the\s+)?(left|right|forward|back|up|down))?$/)
  if (windMatch) {
    const mag = Number(windMatch[1])
    if (!(Math.abs(mag) > 0 && Math.abs(mag) <= 15)) return { ok: false, kind: 'unsupported', reason: 'Wind acceleration must be between -15 and +15 m/s².', suggestions }
    const kindW = windMatch[2]
    const dirWord = windMatch[3]
    let accel = [0, 0, mag]
    if (dirWord) {
      const dv = directionToVector(dirWord)
      accel = dv.map(v => Number((v * mag).toFixed(3)))
    } else if (kindW === 'headwind') accel = [-Math.abs(mag), 0, 0]
    else if (kindW === 'tailwind') accel = [Math.abs(mag), 0, 0]
    const summary = `Add ${kindW} [${accel.join(', ')}] m/s²`
    return {
      ok: true,
      kind: 'what_if',
      rawText: text,
      editPlan: {
        editKind: 'pre_run_edit', effectiveTick: 0, targetId: null, targetName: 'World', param: 'wind',
        after: accel, unit: 'm/s²', summary,
        apply(w) {
          const next = structuredClone(w)
          next.systems ??= emptySystems()
          const p = next.items[actorIndex]?.pos || [0, 0.5, 0]
          next.systems.fields.push({ id: 'whatif-wind-' + Date.now(), type: 'acceleration', enabled: true, center: [...p], size: [50, 50, 50], acceleration: [...accel] })
          return next
        },
      },
      chips: [{ key: 'Edit', value: 'External acceleration field (t = 0)' }, { key: 'Accel', value: `[${accel.join(', ')}] m/s²` }],
      summary,
    }
  }

  //   - Named gravity presets ("Moon gravity", "Mars gravity", "Zero gravity", "Turn off gravity")
  const namedGravMatch = lc.match(/^(?:what if (?:we were on |this were on )?)?(?:(moon|lunar|mars|martian|zero)\s+gravity|turn off gravity|on the (moon)|on (mars))$/)
  if (namedGravMatch) {
    const token = (namedGravMatch[1] || namedGravMatch[2] || namedGravMatch[3] || 'zero').toLowerCase()
    const after = /moon|lunar/.test(token) ? 1.62 : /mars|martian/.test(token) ? 3.72 : 0
    const before = Number(world.gravity)
    const summary = `Gravity ${before.toFixed(2)} → ${after.toFixed(2)} m/s² (${token})`
    return {
      ok: true,
      kind: 'what_if',
      rawText: text,
      editPlan: {
        editKind: 'pre_run_edit', effectiveTick: 0, targetId: null, targetName: 'World', param: 'gravity', before, after, unit: 'm/s²', summary,
        apply(w) { const next = structuredClone(w); next.gravity = after; return next },
      },
      chips: [{ key: 'Edit', value: 'Pre-run gravity preset (t = 0)' }, { key: 'Gravity', value: `${before.toFixed(2)} → ${after.toFixed(2)} m/s²` }],
      summary,
    }
  }

  //   - Bounce / Friction / Gravity edits
  const propMatch = lc.match(/^(?:what if |set |make |made )?(?:the\s+)?(.+?)\s+(?:were|was|is|had)?\s*(bouncier|less bouncy|slipperier|more slippery|rougher|less slippery|higher friction|lower friction|removed|gone|taller|shorter)$/)
  const propNumMatch = lc.match(/^(?:what if |set |make |made )?(?:the\s+)?(.+?)(?:'s)?\s+(friction|bounce|restitution)\s+(?:were|was|is|to|=)\s*(\d*\.?\d+)$/)
  const gravMatch = lc.match(/^(?:what if |set )?gravity\s+(?:were|was|is|to|=)\s*(\d*\.?\d+)(?:\s*m\/s\^?2)?$/)
  if (gravMatch) {
    const after = Number(gravMatch[1])
    if (!(after >= 0 && after <= 50)) return { ok: false, kind: 'unsupported', reason: 'Gravity must be between 0 and 50 m/s².', suggestions }
    const before = Number(world.gravity)
    const summary = `Gravity ${before.toFixed(2)} → ${after.toFixed(2)} m/s²`
    return {
      ok: true,
      kind: 'what_if',
      rawText: text,
      editPlan: {
        editKind: 'pre_run_edit',
        effectiveTick: 0,
        targetId: null,
        targetName: 'World',
        param: 'gravity',
        before,
        after,
        unit: 'm/s²',
        summary,
        apply(w) { const next = structuredClone(w); next.gravity = after; return next },
      },
      chips: [
        { key: 'Edit', value: 'Pre-run world property (t = 0)' },
        { key: 'Gravity', value: `${before.toFixed(2)} → ${after.toFixed(2)} m/s²` },
      ],
      summary,
    }
  }

  if (propMatch || propNumMatch) {
    try {
      const targetPhrase = propMatch ? propMatch[1] : propNumMatch[1]
      const target = resolveObject(world, targetPhrase, assets)
      if (propNumMatch) {
        const key = propNumMatch[2] === 'friction' ? 'friction' : 'bounce'
        const val = Number(propNumMatch[3])
        if (!(val >= 0 && val <= 1.5)) throw Error(`${key} must be between 0 and 1.5.`)
        const before = Number(target.item[key] ?? 0.5)
        const summary = `${target.item.name} ${key} ${before.toFixed(2)} → ${val.toFixed(2)}`
        return {
          ok: true,
          kind: 'what_if',
          rawText: text,
          editPlan: {
            editKind: 'pre_run_edit',
            effectiveTick: 0,
            targetIndex: target.index,
            targetId: target.item.id,
            targetName: target.item.name,
            param: key,
            before,
            after: val,
            unit: '',
            summary,
            apply(w) { const next = structuredClone(w); const o = next.items.find(x => x.id === target.item.id); if (o) o[key] = val; return next },
          },
          chips: [
            { key: 'Edit', value: 'Pre-run property change (t = 0)' },
            { key: 'Object', value: target.item.name },
            { key: key, value: `${before.toFixed(2)} → ${val.toFixed(2)}` },
          ],
          summary,
        }
      }
      const adj = propMatch[2]
      let param, before, after, summary, apply
      if (adj === 'bouncier' || adj === 'less bouncy') {
        param = 'bounce'
        before = Number(target.item.bounce ?? 0.4)
        after = adj === 'bouncier' ? Math.min(0.95, Number((before + 0.35).toFixed(2))) : Math.max(0.05, Number((before - 0.3).toFixed(2)))
        summary = `${target.item.name} bounce ${before.toFixed(2)} → ${after.toFixed(2)}`
        apply = w => { const next = structuredClone(w); const o = next.items.find(x => x.id === target.item.id); if (o) o.bounce = after; return next }
      } else if (/slipper|rough|friction/.test(adj)) {
        param = 'friction'
        before = Number(target.item.friction ?? 0.5)
        const lowerFric = /slipper|lower/.test(adj) && !/less slippery/.test(adj)
        after = lowerFric ? Math.max(0.05, Number((before * 0.3).toFixed(2))) : Math.min(1.2, Number((before * 1.8 + 0.2).toFixed(2)))
        summary = `${target.item.name} friction ${before.toFixed(2)} → ${after.toFixed(2)}`
        apply = w => { const next = structuredClone(w); const o = next.items.find(x => x.id === target.item.id); if (o) o.friction = after; return next }
      } else if (adj === 'taller' || adj === 'shorter') {
        param = 'height'
        before = Number(target.item.size[1])
        after = Number((before * (adj === 'taller' ? 1.5 : 0.65)).toFixed(3))
        summary = `${target.item.name} height ${before.toFixed(2)} → ${after.toFixed(2)} m`
        apply = w => {
          const next = structuredClone(w)
          const o = next.items.find(x => x.id === target.item.id)
          if (o) {
            const dy = (after - o.size[1]) / 2
            o.size[1] = after
            o.pos[1] = Number((o.pos[1] + dy).toFixed(4))
          }
          return next
        }
      } else if (adj === 'removed' || adj === 'gone') {
        param = 'remove'
        before = 'present'
        after = 'removed'
        summary = `Remove ${target.item.name}`
        apply = w => {
          const next = structuredClone(w)
          next.items = next.items.filter(x => x.id !== target.item.id)
          return next
        }
      }
      return {
        ok: true,
        kind: 'what_if',
        rawText: text,
        editPlan: {
          editKind: 'pre_run_edit',
          effectiveTick: 0,
          targetIndex: target.index,
          targetId: target.item.id,
          targetName: target.item.name,
          param,
          before,
          after,
          unit: param === 'height' ? 'm' : '',
          summary,
          apply,
        },
        chips: [
          { key: 'Edit', value: 'Pre-run scene change (t = 0)' },
          { key: 'Object', value: target.item.name },
          { key: 'Change', value: summary },
        ],
        summary,
      }
    } catch (e) {
      return { ok: false, kind: 'unsupported', reason: e.message, suggestions }
    }
  }

  // 7. Goal compilation (delegates to scenario.js/language.js AND enforces strict negation safety!)
  if (world?.items?.length) {
    try {
      const lookup = vocabulary(world, assets)
      const compiled = compileScenario(text, { engine: 'rapier', world, actor: actorIndex, lookup })
      // Safety invariant: NEVER silently drop a negation/avoidance constraint!
      if (NEGATION_RE.test(text) && !goalHasAvoidRule(compiled.goal)) {
        return {
          ok: false,
          kind: 'unsupported',
          reason: `Your request included an avoidance/negation phrase, but the parsed checks did not include an avoidance rule (${compiled.lines.join(' · ')}). Rephrase as "… without touching <object>".`,
          suggestions,
        }
      }
      return {
        ok: true,
        kind: 'goal',
        rawText: text,
        goalText: text,
        compiled,
        chips: [
          { key: 'Intent', value: 'Goal search' },
          ...compiled.lines.map((l, i) => ({ key: `Check ${i + 1}`, value: l })),
        ],
        summary: compiled.lines.join(' · '),
      }
    } catch (err) {
      return {
        ok: false,
        kind: 'unsupported',
        reason: err.message || 'I could not understand that request in this scene.',
        suggestions,
      }
    }
  }

  return {
    ok: false,
    kind: 'unsupported',
    reason: 'I could not interpret that request. Try one of the supported prompts below.',
    suggestions,
  }
}
