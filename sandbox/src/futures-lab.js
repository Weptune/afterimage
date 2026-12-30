// Interactive Visual Branch DAG & Live What-If Parameter Lab for Afterimage Futures.
//
// 1. renderBranchTreeSvg(): Compact interactive SVG tree visualizing parent -> child branches
//    with status coloring (Pass / Fail / Mismatch / Open), active & compare rings, and one-click
//    branch switching or comparison.
// 2. LAB_PARAMETERS + applyLabParameter(): Pure parameter mutators for live 3D What-If scrubbing
//    (Position X/Y/Z, Bounce, Friction, Mass scale, Gravity, Lateral Crosswind Z).
// 3. sweepLabParameter(): Computes an 11-point Pass/Fail stability ribbon across any parameter
//    range and pinpoints exact Pass <-> Fail boundary intervals!

import { escape } from './ui.js'
import { emptySystems } from './systems.js'
import { RapierFuturesBackend } from './futures-backend.js'

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v))
const round3 = x => Number(x.toFixed(3))

export const LAB_PARAMETERS = [
  { id: 'posZ', label: 'Position Z (left / right)', scope: 'object', min: -0.6, max: 0.6, step: 0.02, unit: 'm', fmt: v => `${(v * 100).toFixed(0)} cm`, defaultVal: () => 0 },
  { id: 'posX', label: 'Position X (forward / back)', scope: 'object', min: -0.6, max: 0.6, step: 0.02, unit: 'm', fmt: v => `${(v * 100).toFixed(0)} cm`, defaultVal: () => 0 },
  { id: 'posY', label: 'Position Y (up / down)', scope: 'object', min: -0.35, max: 0.45, step: 0.02, unit: 'm', fmt: v => `${(v * 100).toFixed(0)} cm`, defaultVal: () => 0 },
  { id: 'bounce', label: 'Bounce (restitution)', scope: 'object', min: 0.05, max: 0.95, step: 0.03, unit: '', fmt: v => v.toFixed(2), defaultVal: o => Number((o?.bounce ?? 0.4).toFixed(2)) },
  { id: 'friction', label: 'Surface friction', scope: 'object', min: 0.04, max: 1.3, step: 0.04, unit: '', fmt: v => v.toFixed(2), defaultVal: o => Number((o?.friction ?? 0.5).toFixed(2)) },
  { id: 'massScale', label: 'Mass multiplier', scope: 'object', min: 0.25, max: 4.0, step: 0.15, unit: '×', fmt: v => `${v.toFixed(2)}×`, defaultVal: () => 1.0 },
  { id: 'gravity', label: 'World gravity', scope: 'world', min: 0.5, max: 16.0, step: 0.5, unit: 'm/s²', fmt: v => `${v.toFixed(1)} m/s²`, defaultVal: (_, w) => Number((w?.gravity ?? 9.81).toFixed(1)) },
  { id: 'crosswindZ', label: 'Lateral crosswind (Z)', scope: 'world', min: -3.5, max: 3.5, step: 0.25, unit: 'm/s²', fmt: v => `${v > 0 ? '+' : ''}${v.toFixed(2)} m/s²`, defaultVal: () => 0 },
]

export function getLabParam(paramId) {
  return LAB_PARAMETERS.find(p => p.id === paramId) || LAB_PARAMETERS[0]
}

// Apply a single What-If Lab parameter value to a cloned world and return { world, summary, editPlan }.
export function applyLabParameter(baseWorld, actorIndex, targetId, paramId, rawValue) {
  const spec = getLabParam(paramId)
  const val = clamp(Number(rawValue), spec.min, spec.max)
  const targetObj = baseWorld.items.find(o => o.id === targetId) || baseWorld.items[actorIndex] || baseWorld.items[0]
  const tName = targetObj?.name || 'Object'

  const apply = w => {
    const next = structuredClone(w)
    const obj = next.items.find(o => o.id === targetObj?.id)
    if (paramId === 'posZ' && obj) obj.pos[2] = round3(obj.pos[2] + val)
    else if (paramId === 'posX' && obj) obj.pos[0] = round3(obj.pos[0] + val)
    else if (paramId === 'posY' && obj) obj.pos[1] = round3(obj.pos[1] + val)
    else if (paramId === 'bounce' && obj) obj.bounce = round3(val)
    else if (paramId === 'friction' && obj) obj.friction = round3(val)
    else if (paramId === 'massScale' && obj) obj.mass = clamp(round3(obj.mass * val), 0.001, 10000)
    else if (paramId === 'gravity') next.gravity = round3(val)
    else if (paramId === 'crosswindZ') {
      next.systems ??= emptySystems()
      next.systems.fields = (next.systems.fields || []).filter(f => f.id !== 'whatif-lab-wind')
      if (Math.abs(val) > 0.02) {
        const p = next.items[actorIndex]?.pos || [0, 0.5, 0]
        next.systems.fields.push({
          id: 'whatif-lab-wind',
          type: 'acceleration',
          enabled: true,
          center: [...p],
          size: [50, 50, 50],
          acceleration: [0, 0, round3(val)],
        })
      }
    }
    return next
  }

  let summary
  if (paramId === 'posZ') summary = `Move ${tName} ${Math.abs(val * 100).toFixed(0)} cm ${val >= 0 ? 'right' : 'left'}`
  else if (paramId === 'posX') summary = `Move ${tName} ${Math.abs(val * 100).toFixed(0)} cm ${val >= 0 ? 'forward' : 'back'}`
  else if (paramId === 'posY') summary = `Move ${tName} ${Math.abs(val * 100).toFixed(0)} cm ${val >= 0 ? 'up' : 'down'}`
  else if (paramId === 'bounce') summary = `${tName} bounce → ${val.toFixed(2)}`
  else if (paramId === 'friction') summary = `${tName} friction → ${val.toFixed(2)}`
  else if (paramId === 'massScale') summary = `${tName} mass ${val.toFixed(2)}×`
  else if (paramId === 'gravity') summary = `Gravity → ${val.toFixed(1)} m/s²`
  else summary = `Crosswind Z ${val > 0 ? '+' : ''}${val.toFixed(2)} m/s²`

  return {
    world: apply(baseWorld),
    summary,
    editPlan: {
      editKind: 'pre_run_edit',
      effectiveTick: 0,
      targetId: spec.scope === 'object' ? targetObj?.id : null,
      targetName: spec.scope === 'object' ? tName : 'World',
      param: paramId,
      after: val,
      summary,
      apply,
    },
  }
}

// Evaluate an 11-point Pass/Fail stability ribbon across the chosen What-If parameter!
export function sweepLabParameter({
  baseWorld,
  actorIndex,
  targetId,
  paramId,
  actionSequence,
  goalText,
  seconds = 4,
  assets = new Map(),
  steps = 11,
}) {
  const spec = getLabParam(paramId)
  const samples = []
  for (let i = 0; i < steps; i++) {
    const frac = steps === 1 ? 0.5 : i / (steps - 1)
    const val = round3(spec.min + frac * (spec.max - spec.min))
    const { world, summary } = applyLabParameter(baseWorld, actorIndex, targetId, paramId, val)
    const prep = RapierFuturesBackend.prepareWorld(world, actorIndex, goalText, assets)
    const row = RapierFuturesBackend.replayCandidate(prep, actionSequence, seconds, { substeps: 1 })
    samples.push({
      val,
      label: spec.fmt(val),
      summary,
      pass: row.score ? Boolean(row.score.pass) : null,
      loss: Number((row.score?.loss ?? 0).toFixed(3)),
    })
  }

  // Locate Pass <-> Fail transition boundaries
  const flips = []
  for (let i = 1; i < samples.length; i++) {
    if (samples[i - 1].pass !== null && samples[i].pass !== null && samples[i - 1].pass !== samples[i].pass) {
      flips.push({
        from: samples[i - 1],
        to: samples[i],
        text: `${samples[i - 1].pass ? 'Pass → Fail' : 'Fail → Pass'} between ${samples[i - 1].label} and ${samples[i].label}`,
      })
    }
  }
  const passCount = samples.filter(s => s.pass === true).length
  return {
    paramId,
    spec,
    samples,
    flips,
    passCount,
    totalCount: samples.length,
    summaryText: flips.length
      ? `${passCount}/${samples.length} settings pass · ${flips.map(f => f.text).join(' · ')}`
      : passCount === samples.length
        ? `Passes across entire tested range (${spec.fmt(spec.min)} to ${spec.fmt(spec.max)})`
        : `Fails across entire tested range (${spec.fmt(spec.min)} to ${spec.fmt(spec.max)})`,
  }
}

// Render an interactive SVG Branch Tree DAG for the Branches pane.
export function renderBranchTreeSvg(store) {
  const ids = store.branchOrder
  if (!ids.length) return ''

  // Build parent -> children map and compute topological (depth, row) coordinates
  const childrenMap = new Map()
  const roots = []
  for (const id of ids) {
    const b = store.branches.get(id)
    if (!b) continue
    if (b.parentId && store.branches.has(b.parentId)) {
      if (!childrenMap.has(b.parentId)) childrenMap.set(b.parentId, [])
      childrenMap.get(b.parentId).push(id)
    } else {
      roots.push(id)
    }
  }

  const coords = new Map() // id -> { depth, row }
  let nextRow = 0
  let maxDepth = 0
  const visited = new Set()

  function place(id, depth) {
    if (visited.has(id)) return
    visited.add(id)
    if (depth > maxDepth) maxDepth = depth
    const kids = childrenMap.get(id) || []
    if (!kids.length) {
      coords.set(id, { depth, row: nextRow++ })
      return
    }
    const startRow = nextRow
    for (const k of kids) place(k, depth + 1)
    const endRow = Math.max(startRow, nextRow - 1)
    coords.set(id, { depth, row: (startRow + endRow) / 2 })
  }
  for (const r of roots) place(r, 0)
  for (const id of ids) if (!visited.has(id)) place(id, 0)

  const colW = 112
  const rowH = 44
  const padX = 16
  const padY = 18
  const svgW = Math.max(260, (maxDepth + 1) * colW + padX * 2)
  const svgH = Math.max(66, Math.max(1, nextRow) * rowH + padY * 2 - 8)
  const nodePos = id => {
    const c = coords.get(id)
    return { x: padX + c.depth * colW + 46, y: padY + c.row * rowH + 14 }
  }

  const activeId = store.ui.activeBranchId
  const cmpId = store.ui.showGhost ? store.ui.compareBranchId : null

  // Draw smooth Bezier edges
  const edges = []
  for (const id of ids) {
    const b = store.branches.get(id)
    if (!b?.parentId || !coords.has(b.parentId)) continue
    const p0 = nodePos(b.parentId)
    const p1 = nodePos(id)
    const mx = (p0.x + p1.x) / 2
    edges.push(`<path class="ftTreeEdge" d="M ${p0.x + 36} ${p0.y} C ${mx} ${p0.y}, ${mx} ${p1.y}, ${p1.x - 36} ${p1.y}"/>`)
  }

  // Draw clickable nodes
  const nodes = []
  for (const id of ids) {
    const b = store.branches.get(id)
    const p = nodePos(id)
    const isAct = id === activeId
    const isCmp = id === cmpId
    const pass = b.predictedMetrics?.pass
    const tone = b.replayStatus === 'mismatch'
      ? 'mismatch'
      : pass === true ? 'pass' : pass === false ? 'fail' : 'open'
    const shortLbl = b.label.length > 13 ? b.label.slice(0, 12) + '…' : b.label
    const tag = b.editKind === 'replan' ? 'replan'
      : b.editKind === 'multi_push' ? 'multi'
      : b.editKind === 'live_intervention' ? `t=${b.forkTimeSec}s`
      : b.editKind === 'pre_run_edit' ? 'edit'
      : 'root'
    nodes.push(
      `<g class="ftTreeNode ${tone}${isAct ? ' active' : ''}${isCmp ? ' cmp' : ''}" data-tree-act="${id}" transform="translate(${p.x - 42},${p.y - 16})">` +
        `<title>${escape(b.label)} — ${escape(b.editSummary || '')} (Click to open)</title>` +
        `<rect width="84" height="32" rx="7"/>` +
        `<text class="ftTreeTitle" x="42" y="13" text-anchor="middle">${escape(shortLbl)}</text>` +
        `<text class="ftTreeSub" x="42" y="25" text-anchor="middle">${escape(tag)}${pass === true ? ' · ✓' : pass === false ? ' · ×' : ''}</text>` +
      `</g>`
    )
  }

  return `<div class="ftTreeWrap"><svg class="ftTreeSvg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" role="img" aria-label="Future branch tree">${edges.join('')}${nodes.join('')}</svg></div>`
}
