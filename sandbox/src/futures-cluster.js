// Mechanism-clustered outcome discovery and human-readable physical explanations.
// Groups 256+ simulated futures into structurally distinct mechanisms (contact order,
// success/violation mode, terminal region, other-body displacements, trajectory separation)
// and highlights: Reliable success, Structurally different success(es), Near miss, Revealing failure.

import { deviation } from './branches.js'

function speedOf(row) {
  return Math.hypot(...(row.vel || [0, 0, 0]))
}

function headingDeg(row) {
  const [x = 0, , z = 0] = row.vel || []
  return Math.round((Math.atan2(z, x) * 180 / Math.PI + 360) % 360)
}

function contactNames(row, world) {
  return (row.hits || []).map(([idx, tick]) => ({
    idx,
    tick,
    timeSec: tick / 120,
    name: (world.items[idx]?.name || `#${idx + 1}`).replaceAll('_', ' '),
  }))
}

function avoidIndicesOf(goal) {
  const set = new Set()
  for (const r of goal?.rules || []) {
    if (r.kind === 'avoid' && r.target != null) set.add(r.target)
    if (r.kind === 'avoidAll' && Array.isArray(r.targets)) for (const t of r.targets) set.add(t)
  }
  return set
}

function targetIndicesOf(goal) {
  const set = new Set()
  for (const r of goal?.rules || []) {
    if (r.target != null && r.kind !== 'avoid') set.add(r.target)
    if (Array.isArray(r.targets) && r.kind !== 'avoidAll') for (const t of r.targets) set.add(t)
    if (r.via != null) set.add(r.via)
  }
  return set
}

// Compute physical mechanism signature for a simulated row.
export function mechanismSignature(row, world, goal = null, cellSize = 0.25) {
  const contacts = (row.hits || []).map(([i]) => i)
  const avoidSet = avoidIndicesOf(goal)
  const hitForbidden = contacts.some(i => avoidSet.has(i))
  const pass = goal ? Boolean(row.score?.pass) : null
  const status = goal ? (pass ? 'pass' : hitForbidden ? 'violation' : 'miss') : 'open'

  // Collapse repeated trailing noise contacts after first 3 distinct contacts
  const contactKey = contacts.slice(0, 3).join('>') || 'direct'
  // Classify launch arc height (flat roll vs medium vs high lob) so high-arc vs low-direct separate cleanly
  const lobBand = row.height > 0.45 ? 'high_arc' : row.height > 0.16 ? 'mid_arc' : 'low'
  const p = row.path || []
  const endX = p.length >= 3 ? p[p.length - 3] : 0
  const endZ = p.length >= 3 ? p[p.length - 1] : 0
  const binX = Math.floor(endX / Math.max(0.15, cellSize))
  const binZ = Math.floor(endZ / Math.max(0.15, cellSize))
  // Side sign relative to launch-to-end lateral deflection (separates left-around vs right-around routes!)
  const midIdx = Math.floor((p.length / 3) * 0.5) * 3
  const midZ = p.length > midIdx + 2 ? p[midIdx + 2] : endZ
  const startZ = p.length >= 3 ? p[2] : 0
  const lateralBand = midZ - startZ > 0.18 ? 'posZ' : midZ - startZ < -0.18 ? 'negZ' : 'center'
  const movedKey = (row.moved || []).slice(0, 3).join(',')

  return {
    key: `${status}|${contactKey}|${lobBand}|${lateralBand}`,
    fineKey: `${status}|${contactKey}|${lobBand}|${lateralBand}|${binX},${binZ}|m:${movedKey}`,
    status,
    contactKey,
    lobBand,
    lateralBand,
    hitForbidden,
    endBin: `${binX},${binZ}`,
  }
}

// Estimate local velocity-space robustness: what fraction of nearby velocities in the pool
// also pass the goal? Gives a concrete, honest measure of margin/reliability.
function localStabilityScore(row, allRows, goal) {
  if (!goal || !row.score?.pass) return { nearbyPass: 0, nearbyTotal: 0, ratio: 0 }
  const v0 = row.vel || [0, 0, 0]
  const spd = Math.max(1.0, Math.hypot(...v0))
  const radius = Math.max(0.35, 0.12 * spd)
  let nearbyPass = 0, nearbyTotal = 0
  for (const r of allRows) {
    if (!r.id || r === row || !r.vel) continue
    const dv = Math.hypot(r.vel[0] - v0[0], r.vel[1] - v0[1], r.vel[2] - v0[2])
    if (dv <= radius) {
      nearbyTotal += 1
      if (r.score?.pass) nearbyPass += 1
    }
  }
  return { nearbyPass, nearbyTotal, ratio: nearbyTotal ? nearbyPass / nearbyTotal : 0 }
}

function buildExplanation(row, world, goal, role, stability) {
  const contacts = contactNames(row, world)
  const avoidSet = avoidIndicesOf(goal)
  const targetSet = targetIndicesOf(goal)
  const spd = speedOf(row).toFixed(2)
  const deg = headingDeg(row)
  const seq = contacts.length
    ? contacts.slice(0, 3).map(c => `${c.name} (${c.timeSec.toFixed(2)}s)`).join(' → ')
    : 'No intermediate contacts'

  const movedNames = (row.moved || [])
    .map(i => (world.items[i]?.name || `#${i + 1}`).replaceAll('_', ' '))
    .slice(0, 3)

  if (!goal) {
    return `${spd} m/s at ${deg}° · ${seq}` + (movedNames.length ? ` · Moved ${movedNames.join(', ')}` : ` · Travel ${row.distance.toFixed(2)} m`)
  }

  if (row.score?.pass) {
    const firstNonTarget = contacts.find(c => !targetSet.has(c.idx))
    const mechanism = firstNonTarget
      ? `Bounces off ${firstNonTarget.name} at ${firstNonTarget.timeSec.toFixed(2)} s`
      : row.height > 0.45
        ? `High arc (${(row.height * 100).toFixed(0)} cm rise) clearing obstacles`
        : `Direct route (${spd} m/s)`
    const marginNote = stability.nearbyTotal > 0
      ? ` · ${stability.nearbyPass}/${stability.nearbyTotal} nearby launches also work`
      : ''
    return `${mechanism}${marginNote}. Contacts: ${seq}.`
  }

  // Failing attempt explanation
  const forbiddenHit = contacts.find(c => avoidSet.has(c.idx))
  if (forbiddenHit) {
    const passedOther = (row.score?.tests || []).filter(t => t.pass).length
    const totalTests = (row.score?.tests || []).length
    return `Touched forbidden ${forbiddenHit.name} at ${forbiddenHit.timeSec.toFixed(2)} s (${passedOther}/${totalTests} checks met)` +
      (movedNames.length ? ` · Displaced ${movedNames.join(', ')}.` : '.')
  }
  const failedTests = (row.score?.tests || []).filter(t => !t.pass).map(t => t.detail).slice(0, 2)
  return (failedTests.length ? failedTests.join(' · ') : `Goal unmet (${row.score?.passed ?? 0}/${row.score?.tests?.length ?? 0})`) +
    ` · Contacts: ${seq}.`
}

// Cluster all simulated rows and pick representative outcomes with explanations.
export function clusterFutures(rows, world, goal = null, actorIndex = 0) {
  const attempts = (rows || []).filter(r => r && r.id !== 0 && r.path)
  const original = (rows || []).find(r => r && r.id === 0) || null
  const actor = world?.items?.[actorIndex]
  const cellSize = Math.max(0.2, actor ? Math.max(...actor.size) * 2.5 : 0.25)

  const groups = new Map()
  for (const row of attempts) {
    const sig = mechanismSignature(row, world, goal, cellSize)
    if (!groups.has(sig.key)) {
      groups.set(sig.key, {
        key: sig.key,
        sig,
        rows: [],
      })
    }
    groups.get(sig.key).rows.push(row)
  }

  // Sort rows within each cluster: passing lowest-speed / best-loss first, else lowest-loss first
  const clusterList = []
  for (const g of groups.values()) {
    g.rows.sort((a, b) => {
      const pa = a.score?.pass ? 1 : 0
      const pb = b.score?.pass ? 1 : 0
      if (pa !== pb) return pb - pa
      const la = a.score?.loss ?? 0
      const lb = b.score?.loss ?? 0
      if (Math.abs(la - lb) > 1e-4) return la - lb
      return speedOf(a) - speedOf(b) || a.id - b.id
    })
    clusterList.push({
      key: g.key,
      sig: g.sig,
      count: g.rows.length,
      passCount: g.rows.filter(r => r.score?.pass).length,
      best: g.rows[0],
      rows: g.rows,
    })
  }

  const representatives = []
  const usedIds = new Set()

  if (goal) {
    const passingClusters = clusterList.filter(c => c.passCount > 0)
    const failingClusters = clusterList.filter(c => c.passCount === 0)

    // 1. Reliable success: choose passing launch with strongest neighborhood survival + cluster size
    if (passingClusters.length) {
      let bestReliable = null
      let bestScore = -Infinity
      for (const c of passingClusters) {
        // Check top 5 launches in this passing cluster for stability
        for (const r of c.rows.slice(0, 5)) {
          if (!r.score?.pass) continue
          const st = localStabilityScore(r, attempts, goal)
          const score = st.ratio * 3 + Math.min(2, Math.log1p(c.passCount) * 0.5) - 0.04 * speedOf(r)
          if (score > bestScore) {
            bestScore = score
            bestReliable = { row: r, cluster: c, stability: st }
          }
        }
      }
      if (bestReliable) {
        usedIds.add(bestReliable.row.id)
        representatives.push({
          role: 'reliable_success',
          badge: 'Reliable success',
          tone: 'pass',
          clusterKey: bestReliable.cluster.key,
          clusterCount: bestReliable.cluster.passCount,
          row: bestReliable.row,
          stability: bestReliable.stability,
          explanation: buildExplanation(bestReliable.row, world, goal, 'reliable_success', bestReliable.stability),
        })
      }

      // 2. Structurally different success(es): pick from distinct contact/lateral/arc clusters with real path separation
      const pickedRows = bestReliable ? [bestReliable.row] : []
      const altClusters = passingClusters
        .filter(c => !bestReliable || c.key !== bestReliable.cluster.key)
        .sort((a, b) => b.passCount - a.passCount || speedOf(a.best) - speedOf(b.best))

      for (const c of altClusters) {
        if (representatives.filter(x => x.role === 'different_success').length >= 2) break
        const cand = c.best
        if (usedIds.has(cand.id)) continue
        const minSep = pickedRows.length ? Math.min(...pickedRows.map(p => deviation(p.path, cand.path))) : Infinity
        const diffContact = pickedRows.every(p => (p.hits || []).map(h => h[0]).join('/') !== (cand.hits || []).map(h => h[0]).join('/'))
        if (diffContact || minSep >= 0.22) {
          usedIds.add(cand.id)
          pickedRows.push(cand)
          const st = localStabilityScore(cand, attempts, goal)
          representatives.push({
            role: 'different_success',
            badge: representatives.some(x => x.role === 'different_success') ? 'Third route' : 'Different route',
            tone: 'alt',
            clusterKey: c.key,
            clusterCount: c.passCount,
            row: cand,
            stability: st,
            separationFromPrimaryM: pickedRows[0] ? Number(deviation(pickedRows[0].path, cand.path).toFixed(2)) : 0,
            explanation: buildExplanation(cand, world, goal, 'different_success', st),
          })
        }
      }
    }

    // 3. Near miss: closest failing attempt by goal loss (especially one that meets >= 1 rule or barely clips obstacle)
    const allFails = attempts.filter(r => !r.score?.pass && !usedIds.has(r.id))
    allFails.sort((a, b) => (b.score?.passed ?? 0) - (a.score?.passed ?? 0) || (a.score?.loss ?? 99) - (b.score?.loss ?? 99))
    if (allFails.length) {
      const near = allFails[0]
      usedIds.add(near.id)
      const c = clusterList.find(g => g.rows.includes(near))
      representatives.push({
        role: 'near_miss',
        badge: 'Near miss',
        tone: 'warn',
        clusterKey: c?.key || 'near_miss',
        clusterCount: c?.count || 1,
        row: near,
        stability: { nearbyPass: 0, nearbyTotal: 0, ratio: 0 },
        explanation: buildExplanation(near, world, goal, 'near_miss', { nearbyPass: 0, nearbyTotal: 0, ratio: 0 }),
      })
    }

    // 4. Revealing failure: a distinct failure mechanism (e.g. forbidden contact, high displacement, or distinct miss cluster)
    const revCandidates = failingClusters
      .map(c => c.best)
      .filter(r => !usedIds.has(r.id))
      .sort((a, b) => {
        const aViol = mechanismSignature(a, world, goal, cellSize).hitForbidden ? 1 : 0
        const bViol = mechanismSignature(b, world, goal, cellSize).hitForbidden ? 1 : 0
        if (aViol !== bViol) return bViol - aViol
        return (b.shifted || 0) - (a.shifted || 0) || (b.hits?.length || 0) - (a.hits?.length || 0)
      })
    if (revCandidates.length) {
      const rev = revCandidates[0]
      usedIds.add(rev.id)
      const c = clusterList.find(g => g.rows.includes(rev))
      representatives.push({
        role: 'revealing_failure',
        badge: 'Revealing failure',
        tone: 'fail',
        clusterKey: c?.key || 'revealing_failure',
        clusterCount: c?.count || 1,
        row: rev,
        stability: { nearbyPass: 0, nearbyTotal: 0, ratio: 0 },
        explanation: buildExplanation(rev, world, goal, 'revealing_failure', { nearbyPass: 0, nearbyTotal: 0, ratio: 0 }),
      })
    }
  } else {
    // Open exploration ("What could happen?"): pick up to 5 maximally diverse physical outcomes
    const sorted = [...clusterList].sort((a, b) =>
      (b.best.shifted || 0) - (a.best.shifted || 0) ||
      (b.best.hits?.length || 0) - (a.best.hits?.length || 0) ||
      b.count - a.count
    )
    const picked = []
    for (const c of sorted) {
      if (representatives.length >= 5) break
      const cand = c.best
      if (picked.length && picked.every(p => deviation(p.path, cand.path) < 0.25 && (p.hits || []).map(h => h[0]).join('/') === (cand.hits || []).map(h => h[0]).join('/'))) {
        continue
      }
      picked.push(cand)
      const firstHit = (cand.hits || [])[0]
      const badge = firstHit
        ? `Via ${(world.items[firstHit[0]]?.name || 'object').replaceAll('_', ' ')}`
        : cand.height > 0.45 ? 'High arc' : 'Clear roll'
      representatives.push({
        role: 'open_mechanism',
        badge,
        tone: 'alt',
        clusterKey: c.key,
        clusterCount: c.count,
        row: cand,
        stability: { nearbyPass: 0, nearbyTotal: 0, ratio: 0 },
        explanation: buildExplanation(cand, world, null, 'open_mechanism', { nearbyPass: 0, nearbyTotal: 0, ratio: 0 }),
      })
    }
  }

  const totalPassed = goal ? attempts.filter(r => r.score?.pass).length : 0
  const distinctPassingRoutes = goal ? clusterList.filter(c => c.passCount > 0).length : 0

  return {
    totalAttempts: attempts.length,
    totalPassed,
    distinctClusters: clusterList.length,
    distinctPassingRoutes,
    original,
    representatives,
    clusters: clusterList,
    unsolvedSummary: goal && totalPassed === 0 && attempts.length > 0
      ? `0 of ${attempts.length} tested launches met every check. Showing the closest near miss and most informative failure.`
      : null,
  }
}

// Pick a passing launch from a different mechanism cluster than `currentRow`.
export function pickDifferentRoute(clusterReport, currentRow) {
  if (!clusterReport?.clusters?.length) return null
  const curHits = (currentRow?.hits || []).map(h => h[0]).join('/')
  const candidates = clusterReport.clusters
    .filter(c => c.passCount > 0)
    .map(c => c.best)
    .filter(r => !currentRow || r.id !== currentRow.id)
  if (!candidates.length) return null
  // Prefer a different contact sequence first, then maximum trajectory deviation
  const diffContact = candidates.filter(r => (r.hits || []).map(h => h[0]).join('/') !== curHits)
  const pool = diffContact.length ? diffContact : candidates
  if (!currentRow?.path) return pool[0]
  return [...pool].sort((a, b) => deviation(b.path, currentRow.path) - deviation(a.path, currentRow.path))[0]
}
