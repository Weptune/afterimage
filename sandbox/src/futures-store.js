// Immutable revision, branch-tree, evidence, and session store for Afterimage Futures.
// Strictly separates immutable simulation/revision facts from transient UI state,
// guards every async computation with a revision token, validates authoritative entity IDs,
// computes complete full-buffer asset + material fingerprints, and NEVER trusts cached
// serialized verification statuses until fresh replay confirms them.

import { worldFingerprint } from './counterfactual.js'
import { emptyContext } from './context.js'

export const FUTURES_SESSION_FORMAT = 'afterimage-futures-session'
export const FUTURES_SESSION_VERSION = 1

export const EPISTEMIC_LABELS = Object.freeze({
  OBSERVED: 'observed',
  INFERRED: 'inferred',
  SIMULATED: 'simulated',
  VERIFIED_IN_MODEL: 'verified_in_model',
})

function fnv1aUpdateBytes(h, bytes) {
  if (!bytes || !bytes.length) return h
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i] & 0xff
    h = Math.imul(h, 16777619) >>> 0
  }
  return h
}

function fnv1aUpdateStr(h, str) {
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i)
    h = Math.imul(h, 16777619) >>> 0
  }
  return h
}

function fnv1aHex(str) {
  return fnv1aUpdateStr(2166136261 >>> 0, str).toString(16).padStart(8, '0')
}

// Canonicalize a world for content fingerprinting:
// strips volatile runtime/session fields (embedded futures session, regenerated asset UUID strings)
// while keeping all physical geometry, transforms, masses, materials, and systems intact.
// Full mesh vertex/index content is separately hashed by assetFingerprint().
export function canonicalWorldForFingerprint(world) {
  const clean = structuredClone(world)
  if (clean?.context?.extensions?.futures) {
    delete clean.context.extensions.futures
    if (!Object.keys(clean.context.extensions).length) delete clean.context.extensions
  }
  // Strip volatile asset UUID keys (restore() assigns fresh UUIDs per load); actual mesh bytes are verified by assetFingerprint().
  for (const item of clean?.items ?? []) {
    if (item.asset !== undefined) item.asset = '__asset_ref__'
  }
  return clean
}

export function canonicalWorldFingerprint(world) {
  return worldFingerprint(canonicalWorldForFingerprint(world))
}

// Complete full-buffer geometry + physics-relevant material fingerprint.
// Hashes EVERY vertex and index byte (no 2048-byte truncation!) and every physics-relevant
// item property (size, dynamic, mass, friction, bounce, drag, spread, box, pieces, cavity).
export function assetFingerprint(scene, assets = new Map()) {
  const items = [...(scene?.items ?? [])].sort((a, b) => String(a.id).localeCompare(String(b.id)))
  if (!items.length) return 'af-empty'
  let h = 2166136261 >>> 0
  for (const item of items) {
    const physKey = [
      item.id,
      item.kind,
      item.dynamic ? '1' : '0',
      Number(item.mass ?? 1).toFixed(6),
      Number(item.friction ?? 0.5).toFixed(6),
      Number(item.bounce ?? 0.4).toFixed(6),
      Number(item.drag ?? 0.08).toFixed(6),
      item.spread !== undefined ? Number(item.spread).toFixed(6) : '',
      item.box ? '1' : '0',
      item.pieces ? '1' : '0',
      Array.isArray(item.cavity) ? item.cavity.map(v => Number(v).toFixed(5)).join(',') : '',
      (item.size || []).map(v => Number(v).toFixed(5)).join(','),
    ].join(':')
    h = fnv1aUpdateStr(h, physKey + '|')
    if (item.asset) {
      const a = assets?.get?.(item.asset)
      if (!a) {
        h = fnv1aUpdateStr(h, 'missing_asset|')
      } else {
        const sizeStr = (a.size || []).map(v => Number(v).toFixed(5)).join(',')
        h = fnv1aUpdateStr(h, `mesh:${sizeStr}:${a.vertices?.length ?? 0}:${a.indices?.length ?? 0}:`)
        if (a.vertices?.buffer) {
          const vBytes = new Uint8Array(a.vertices.buffer, a.vertices.byteOffset, a.vertices.byteLength)
          h = fnv1aUpdateBytes(h, vBytes)
        }
        if (a.indices?.buffer) {
          const iBytes = new Uint8Array(a.indices.buffer, a.indices.byteOffset, a.indices.byteLength)
          h = fnv1aUpdateBytes(h, iBytes)
        }
        h = fnv1aUpdateStr(h, '|')
      }
    }
  }
  return 'af2-' + h.toString(16).padStart(8, '0')
}

function deepFreeze(obj) {
  if (!obj || typeof obj !== 'object' || Object.isFrozen(obj)) return obj
  if (ArrayBuffer.isView(obj)) return obj
  Object.freeze(obj)
  for (const k of Object.keys(obj)) deepFreeze(obj[k])
  return obj
}

function clonePlain(obj) {
  return obj === undefined ? undefined : structuredClone(obj)
}

// Validate & normalize action sequence with authoritative entity IDs against `world`.
export function normalizeActionSequence(seq, world = null, defaultActorId = null) {
  if (!Array.isArray(seq)) return []
  const items = world?.items ?? []
  return seq.map(a => {
    if (a.type === 'launch') {
      const tick = Math.max(0, Math.round(Number(a.tick) || 0))
      return {
        type: 'launch',
        tick,
        timeSec: Number((tick / 120).toFixed(4)),
        vel: (a.vel || [0, 0, 0]).map(Number),
        units: 'm/s',
      }
    }
    if (a.type === 'set_vel') {
      const tick = Math.max(0, Math.round(Number(a.tick) || 0))
      let bodyId = a.bodyId ?? defaultActorId ?? null
      if (world && items.length) {
        if (!bodyId && Number.isInteger(a.bodyIndex) && items[a.bodyIndex]) bodyId = items[a.bodyIndex].id
        const resolved = items.find(o => o.id === bodyId)
        if (!resolved) throw Error(`Unknown set_vel target entity ID "${bodyId}".`)
        if (!resolved.dynamic) throw Error(`Cannot push fixed body "${resolved.name}".`)
      }
      return {
        type: 'set_vel',
        tick,
        timeSec: Number((tick / 120).toFixed(4)),
        vel: (a.vel || [0, 0, 0]).map(Number),
        bodyId,
        units: 'm/s',
        label: a.label || `Push @ ${(tick / 120).toFixed(2)}s`,
      }
    }
    if (a.type === 'impulse') {
      const tick = Math.max(0, Math.round(Number(a.tick) || 0))
      let bodyId = a.bodyId ?? null
      const hasIdx = Number.isInteger(a.bodyIndex)
      if (world && items.length) {
        if (bodyId && hasIdx) {
          const atIdx = items[a.bodyIndex]
          if (!atIdx || atIdx.id !== bodyId) {
            throw Error(`Impulse target mismatch: bodyId "${bodyId}" does not match bodyIndex ${a.bodyIndex} ("${atIdx?.id ?? 'none'}").`)
          }
        }
        if (!bodyId && hasIdx) {
          const atIdx = items[a.bodyIndex]
          if (!atIdx) throw Error(`Impulse bodyIndex ${a.bodyIndex} out of bounds.`)
          bodyId = atIdx.id
        }
        if (!bodyId) bodyId = defaultActorId
        const resolved = items.find(o => o.id === bodyId)
        if (!resolved) throw Error(`Unknown impulse target entity ID "${bodyId}".`)
        if (!resolved.dynamic) throw Error(`Cannot apply live impulse to fixed body "${resolved.name}".`)
      } else if (!bodyId) {
        bodyId = defaultActorId
      }
      return {
        type: 'impulse',
        tick,
        timeSec: Number((tick / 120).toFixed(4)),
        dv: (a.dv || [0, 0, 0]).map(Number),
        bodyId,
        units: 'm/s',
        label: a.label || 'Mid-run impulse',
      }
    }
    return clonePlain(a)
  })
}

export class FuturesStore {
  constructor() {
    this._seq = 0
    this._tokenSeq = 0
    this.revisions = new Map()       // revId -> frozen WorldRevision
    this.branches = new Map()        // branchId -> frozen BranchNode
    this.branchOrder = []            // ordered branch IDs for stable UI rendering
    this.evidenceRecords = new Map() // evidenceId -> frozen EvidenceRecord
    this.evidenceVersion = 0
    this.ui = {
      activeBranchId: null,
      compareBranchId: null,
      pinnedBranchIds: new Set(),
      playheadFrame: 0,
      showGhost: false,
      activeTab: 'clusters',
    }
    this._listeners = new Set()
  }

  _nextId(prefix) {
    this._seq += 1
    return `${prefix}_${this._seq}`
  }

  subscribe(fn) {
    this._listeners.add(fn)
    return () => this._listeners.delete(fn)
  }

  _emit(kind, detail = null) {
    for (const fn of this._listeners) {
      try { fn({ kind, detail, store: this }) } catch {}
    }
  }

  clear() {
    this.revisions.clear()
    this.branches.clear()
    this.branchOrder = []
    this.evidenceRecords.clear()
    this.evidenceVersion = 0
    this.ui.activeBranchId = null
    this.ui.compareBranchId = null
    this.ui.pinnedBranchIds.clear()
    this.ui.playheadFrame = 0
    this.ui.showGhost = false
    this._tokenSeq += 1
    this._emit('clear')
  }

  // Create an immutable WorldRevision snapshot (world JSON + canonical world & full asset digests).
  addRevision(world, assets = new Map(), meta = {}) {
    const cleanWorld = clonePlain(world)
    if (cleanWorld?.context?.extensions?.futures) {
      delete cleanWorld.context.extensions.futures
    }
    const fp = canonicalWorldFingerprint(cleanWorld)
    const afp = assetFingerprint(cleanWorld, assets)
    const rev = deepFreeze({
      id: meta.id || this._nextId('rev'),
      parentId: meta.parentId ?? null,
      fingerprint: fp,
      assetFingerprint: afp,
      label: String(meta.label || cleanWorld?.name || 'World'),
      editSummary: String(meta.editSummary || 'Initial world'),
      editKind: meta.editKind || 'root',
      effectiveTick: Math.max(0, Math.round(Number(meta.effectiveTick) || 0)),
      createdAt: meta.createdAt || new Date().toISOString(),
      world: cleanWorld,
    })
    this.revisions.set(rev.id, rev)
    this._emit('revision', rev)
    return rev
  }

  // Create an immutable BranchNode representing one timeline, edit, fork, or replan.
  addBranch(spec) {
    const rev = this.revisions.get(spec.worldRevisionId)
    if (!rev) throw Error(`Unknown world revision: ${spec.worldRevisionId}`)
    const parent = spec.parentId ? this.branches.get(spec.parentId) : null
    if (spec.parentId && !parent) throw Error(`Unknown parent branch: ${spec.parentId}`)

    const id = spec.id || this._nextId('br')
    const forkTick = Math.max(0, Math.round(Number(spec.forkTick ?? 0)))
    // Resolve authoritative actorId + actorIndex against this revision
    let actorId = spec.actorId ?? null
    let actorIndex = Number.isInteger(spec.actorIndex) ? spec.actorIndex : -1
    if (actorId) {
      const idxById = rev.world.items.findIndex(o => o.id === actorId)
      if (idxById >= 0) actorIndex = idxById
    } else if (actorIndex >= 0 && rev.world.items[actorIndex]) {
      actorId = rev.world.items[actorIndex].id
    } else {
      actorIndex = Math.max(0, rev.world.items.findIndex(o => o.dynamic))
      actorId = rev.world.items[actorIndex]?.id ?? null
    }

    const actionSequence = normalizeActionSequence(spec.actionSequence, rev.world, actorId)
    const replayStatus = spec.replayStatus || (spec.verificationStatus === 'multi_rate_verified' || spec.verificationStatus === 'replay_verified' ? 'matched' : 'unverified')
    const rateAgreement = spec.rateAgreement || (spec.verificationStatus === 'multi_rate_verified' ? 'agreed' : spec.verificationStatus === 'rate_sensitive' ? 'sensitive' : 'not_checked')

    const node = deepFreeze({
      id,
      parentId: spec.parentId ?? null,
      rootRevisionId: parent ? parent.rootRevisionId : rev.id,
      worldRevisionId: rev.id,
      worldFingerprint: rev.fingerprint,
      assetFingerprint: rev.assetFingerprint,
      label: String(spec.label || (parent ? `Branch ${this.branchOrder.length + 1}` : 'Original')),
      editKind: spec.editKind || (parent ? 'replan' : 'root'),
      editSummary: String(spec.editSummary || rev.editSummary || ''),
      forkTick,
      forkTimeSec: Number((forkTick / 120).toFixed(4)),
      timebase: clonePlain(spec.timebase || { hz: 120, displayHz: 60 }),
      durationSeconds: Number(spec.durationSeconds ?? 4),
      actorId,
      actorIndex,
      actorName: String(spec.actorName || rev.world?.items?.[actorIndex]?.name || 'Actor'),
      actionSequence,
      goalText: String(spec.goalText || ''),
      interpretation: clonePlain(spec.interpretation || null),
      seed: Number.isInteger(spec.seed) ? spec.seed : 1,
      evidenceVersion: Number.isInteger(spec.evidenceVersion) ? spec.evidenceVersion : this.evidenceVersion,
      engine: spec.engine || 'rapier',
      epistemicLabel: (replayStatus === 'matched' && rateAgreement === 'agreed')
        ? EPISTEMIC_LABELS.VERIFIED_IN_MODEL
        : (spec.epistemicLabel === EPISTEMIC_LABELS.INFERRED ? EPISTEMIC_LABELS.INFERRED : EPISTEMIC_LABELS.SIMULATED),
      predictedMetrics: clonePlain(spec.predictedMetrics || null),
      historicalMetrics: clonePlain(spec.historicalMetrics || null),
      verificationStatus: spec.verificationStatus || 'unverified',
      replayStatus,
      rateAgreement,
      mismatchDetails: clonePlain(spec.mismatchDetails || null),
      causalNote: spec.causalNote ? String(spec.causalNote) : null,
      createdAt: spec.createdAt || new Date().toISOString(),
    })
    this.branches.set(id, node)
    if (!this.branchOrder.includes(id)) this.branchOrder.push(id)
    if (!this.ui.activeBranchId) this.ui.activeBranchId = id
    this._emit('branch_added', node)
    return node
  }

  // Update a branch with freshly recomputed metrics & verification status.
  // Compares fresh results against any saved historicalMetrics so tampered sessions
  // are surfaced immediately and NEVER masked by cached status!
  applyRecomputedVerification(branchId, fresh, expectedToken = null) {
    if (expectedToken && !this.isFresh(expectedToken)) return null
    const existing = this.branches.get(branchId)
    if (!existing) return null

    const hist = existing.historicalMetrics
    let replayStatus = fresh.replayMatches === false ? 'mismatch' : (fresh.replayChecked ? 'matched' : 'unverified')
    let mismatchDetails = null

    if (hist) {
      const checks = []
      if (hist.checksum != null && fresh.metrics?.checksum != null && hist.checksum !== fresh.metrics.checksum) {
        checks.push(`checksum saved=${hist.checksum} vs recomputed=${fresh.metrics.checksum}`)
      }
      if (hist.pass !== null && hist.pass !== undefined && fresh.metrics?.pass !== null && hist.pass !== fresh.metrics.pass) {
        checks.push(`goal saved=${hist.pass ? 'Pass' : 'Fail'} vs recomputed=${fresh.metrics.pass ? 'Pass' : 'Fail'}`)
      }
      if (checks.length) {
        replayStatus = 'mismatch'
        mismatchDetails = {
          reasons: checks,
          savedPass: hist.pass ?? null,
          savedChecksum: hist.checksum ?? null,
          recomputedPass: fresh.metrics?.pass ?? null,
          recomputedChecksum: fresh.metrics?.checksum ?? null,
        }
      } else {
        replayStatus = fresh.replayMatches === false ? 'mismatch' : 'matched'
      }
    }

    const rateAgreement = fresh.rateAgreement ?? existing.rateAgreement ?? 'not_checked'
    const verificationStatus = replayStatus === 'mismatch'
      ? 'replay_mismatch'
      : rateAgreement === 'agreed'
        ? 'multi_rate_verified'
        : rateAgreement === 'sensitive'
          ? 'rate_sensitive'
          : replayStatus === 'matched'
            ? 'replay_verified'
            : 'unverified'
    const epistemicLabel = replayStatus === 'matched' && rateAgreement === 'agreed'
      ? EPISTEMIC_LABELS.VERIFIED_IN_MODEL
      : existing.editKind === 'evidence_update' && replayStatus === 'matched'
        ? EPISTEMIC_LABELS.INFERRED
        : EPISTEMIC_LABELS.SIMULATED

    const merged = deepFreeze({
      ...existing,
      predictedMetrics: clonePlain(fresh.metrics),
      replayStatus,
      rateAgreement,
      verificationStatus,
      epistemicLabel,
      mismatchDetails: clonePlain(mismatchDetails),
    })
    this.branches.set(branchId, merged)
    this._emit('branch_updated', merged)
    return merged
  }

  // Explicitly adopt freshly recomputed results while preserving historicalMetrics as an audit record.
  adoptRecomputed(branchId) {
    const existing = this.branches.get(branchId)
    if (!existing) return null
    const merged = deepFreeze({
      ...existing,
      replayStatus: 'matched',
      verificationStatus: existing.rateAgreement === 'agreed' ? 'multi_rate_verified' : 'replay_verified',
      epistemicLabel: existing.rateAgreement === 'agreed' ? EPISTEMIC_LABELS.VERIFIED_IN_MODEL : EPISTEMIC_LABELS.SIMULATED,
      mismatchDetails: null,
      causalNote: existing.historicalMetrics
        ? `Adopted recomputed result. Historical saved record retained (saved ${existing.historicalMetrics.pass ? 'Pass' : 'Fail'}, checksum ${existing.historicalMetrics.checksum ?? '—'}).`
        : existing.causalNote,
    })
    this.branches.set(branchId, merged)
    this._emit('branch_updated', merged)
    return merged
  }

  updateBranchMetrics(branchId, patch, expectedToken = null) {
    if (expectedToken && !this.isFresh(expectedToken)) return null
    const existing = this.branches.get(branchId)
    if (!existing) return null
    if (patch.worldFingerprint && patch.worldFingerprint !== existing.worldFingerprint) return null
    const replayStatus = patch.replayStatus ?? existing.replayStatus
    const rateAgreement = patch.rateAgreement ?? existing.rateAgreement
    const merged = deepFreeze({
      ...existing,
      predictedMetrics: patch.predictedMetrics !== undefined ? clonePlain(patch.predictedMetrics) : existing.predictedMetrics,
      verificationStatus: patch.verificationStatus ?? existing.verificationStatus,
      replayStatus,
      rateAgreement,
      epistemicLabel: patch.epistemicLabel ?? ((replayStatus === 'matched' && rateAgreement === 'agreed') ? EPISTEMIC_LABELS.VERIFIED_IN_MODEL : existing.epistemicLabel),
      causalNote: patch.causalNote !== undefined ? patch.causalNote : existing.causalNote,
      label: patch.label ?? existing.label,
    })
    this.branches.set(branchId, merged)
    this._emit('branch_updated', merged)
    return merged
  }

  getActiveBranch() {
    return this.ui.activeBranchId ? this.branches.get(this.ui.activeBranchId) || null : null
  }

  getActiveRevision() {
    const b = this.getActiveBranch()
    return b ? this.revisions.get(b.worldRevisionId) || null : null
  }

  setActiveBranch(branchId) {
    if (!this.branches.has(branchId)) return null
    this.ui.activeBranchId = branchId
    this._tokenSeq += 1
    this._emit('active_branch', this.branches.get(branchId))
    return this.branches.get(branchId)
  }

  setCompareBranch(branchId) {
    if (branchId !== null && !this.branches.has(branchId)) return null
    this.ui.compareBranchId = branchId
    this._emit('compare_branch', branchId ? this.branches.get(branchId) : null)
    return branchId ? this.branches.get(branchId) : null
  }

  togglePin(branchId) {
    if (!this.branches.has(branchId)) return false
    if (this.ui.pinnedBranchIds.has(branchId)) this.ui.pinnedBranchIds.delete(branchId)
    else this.ui.pinnedBranchIds.add(branchId)
    this._emit('pin_changed', { branchId, pinned: this.ui.pinnedBranchIds.has(branchId) })
    return this.ui.pinnedBranchIds.has(branchId)
  }

  // Record an immutable evidence snapshot scoped to a branch/world (deduplicating identical observation digests!).
  addEvidence(record) {
    if (record.kind === 'observation' && record.payload?.digest) {
      const existing = [...this.evidenceRecords.values()].find(
        e => e.kind === 'observation' &&
          e.payload?.digest === record.payload.digest &&
          (e.branchId ?? null) === (record.branchId ?? null)
      )
      if (existing) return existing
    }
    this.evidenceVersion += 1
    const hasFullObs = record.kind !== 'observation' || (
      Array.isArray(record.payload?.timestampsSec) &&
      Array.isArray(record.payload?.positions) &&
      record.payload.timestampsSec.length >= 4
    )
    const rec = deepFreeze({
      id: record.id || this._nextId('ev'),
      version: this.evidenceVersion,
      kind: record.kind || 'observation',
      branchId: record.branchId ?? null,
      worldFingerprint: record.worldFingerprint ?? null,
      epistemicLabel: record.epistemicLabel || EPISTEMIC_LABELS.OBSERVED,
      needsRelink: !hasFullObs,
      createdAt: record.createdAt || new Date().toISOString(),
      summary: String(record.summary || ''),
      payload: clonePlain(record.payload || null),
    })
    this.evidenceRecords.set(rec.id, rec)
    this._tokenSeq += 1
    this._emit('evidence', rec)
    return rec
  }

  observationsFor(branchId = null, worldFp = null) {
    return [...this.evidenceRecords.values()].filter(e => {
      if (e.kind !== 'observation') return false
      if (branchId && e.branchId && e.branchId !== branchId) return false
      if (worldFp && e.worldFingerprint && e.worldFingerprint !== worldFp) return false
      return true
    })
  }

  beginAsync(context = {}) {
    this._tokenSeq += 1
    const active = this.getActiveBranch()
    return Object.freeze({
      seq: this._tokenSeq,
      branchId: context.branchId ?? active?.id ?? null,
      worldFingerprint: context.worldFingerprint ?? active?.worldFingerprint ?? null,
      goalText: context.goalText ?? active?.goalText ?? '',
      evidenceVersion: this.evidenceVersion,
    })
  }

  invalidateAsync() {
    this._tokenSeq += 1
  }

  isFresh(token, currentWorldFingerprint = null, currentGoalText = null) {
    if (!token) return false
    if (token.seq !== this._tokenSeq) return false
    if (token.evidenceVersion !== this.evidenceVersion) return false
    const active = this.getActiveBranch()
    if (token.branchId && active && active.id !== token.branchId) return false
    if (currentWorldFingerprint && token.worldFingerprint && currentWorldFingerprint !== token.worldFingerprint) return false
    if (currentGoalText !== null && token.goalText !== currentGoalText) return false
    return true
  }

  lineage(branchId) {
    const chain = []
    const seen = new Set()
    let cur = this.branches.get(branchId)
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id)
      chain.unshift(cur)
      cur = cur.parentId ? this.branches.get(cur.parentId) : null
    }
    return chain
  }

  childrenOf(branchId) {
    return this.branchOrder.map(id => this.branches.get(id)).filter(b => b && b.parentId === branchId)
  }

  exportSession() {
    return {
      format: FUTURES_SESSION_FORMAT,
      version: FUTURES_SESSION_VERSION,
      exportedAt: new Date().toISOString(),
      evidenceVersion: this.evidenceVersion,
      activeBranchId: this.ui.activeBranchId,
      compareBranchId: this.ui.compareBranchId,
      pinnedBranchIds: [...this.ui.pinnedBranchIds],
      revisions: [...this.revisions.values()].map(r => clonePlain(r)),
      branches: this.branchOrder.map(id => clonePlain(this.branches.get(id))).filter(Boolean),
      evidenceRecords: [...this.evidenceRecords.values()].map(e => clonePlain(e)),
    }
  }

  attachToWorld(world) {
    const copy = clonePlain(world)
    copy.context ??= emptyContext()
    copy.context.extensions ??= {}
    copy.context.extensions.futures = this.exportSession()
    return copy
  }

  // Restore session with canonical normalization & complete asset verification.
  // CRITICAL: Every restored branch starts as `unverified_saved` with `historicalMetrics`
  // preserved separately so cached serialized statuses can NEVER override fresh replay!
  importSession(payload, currentWorld = null, currentAssets = new Map()) {
    if (!payload || payload.format !== FUTURES_SESSION_FORMAT || payload.version !== FUTURES_SESSION_VERSION) {
      throw Error('Unsupported Afterimage Futures session format or version.')
    }
    if (!Array.isArray(payload.revisions) || !Array.isArray(payload.branches)) {
      throw Error('Malformed Futures session: missing revisions or branches.')
    }
    this.clear()
    const warnings = []
    const mismatches = []
    const curAssetFp = currentWorld ? assetFingerprint(currentWorld, currentAssets) : null
    const curCanonFp = currentWorld ? canonicalWorldFingerprint(currentWorld) : null
    // Map currentWorld items' live asset keys by authoritative id (and fallback by name)
    // because project() assigns fresh in-memory asset UUIDs on every .aiworld load!
    const liveAssetById = new Map()
    const liveAssetByName = new Map()
    if (currentWorld?.items) {
      for (const o of currentWorld.items) {
        if (o.asset && currentAssets?.has(o.asset)) {
          liveAssetById.set(o.id, o.asset)
          if (!liveAssetByName.has(o.name)) liveAssetByName.set(o.name, o.asset)
        }
      }
    }

    for (const r of payload.revisions) {
      if (!r?.id || !r.world) throw Error('Malformed revision in saved Futures session.')
      const revCopy = clonePlain(r)
      // Rebind stale saved asset UUIDs to live currentAssets keys so both assetFingerprint() and Rapier prepareWorld() use the actual loaded meshes!
      if (revCopy.world?.items && currentAssets?.size) {
        for (const o of revCopy.world.items) {
          if (o.asset && !currentAssets.has(o.asset)) {
            const liveKey = liveAssetById.get(o.id) || liveAssetByName.get(o.name)
            if (liveKey) o.asset = liveKey
          }
        }
      }
      // Recompute canonical fingerprint of the stored revision world to support both v1 and canonicalized files seamlessly
      const computedCanonFp = canonicalWorldFingerprint(revCopy.world)
      const computedAssetFp = currentAssets?.size ? assetFingerprint(revCopy.world, currentAssets) : revCopy.assetFingerprint
      // Detect real asset tampering whenever saved revision carries a full af2- fingerprint
      if (revCopy.assetFingerprint && revCopy.assetFingerprint.startsWith('af2-') && computedAssetFp && revCopy.assetFingerprint !== computedAssetFp) {
        // Also check against currentWorld's assetFingerprint if revision is root
        if (curAssetFp && revCopy.assetFingerprint !== curAssetFp && revCopy.editKind === 'root') {
          mismatches.push({
            kind: 'asset_mismatch',
            revisionId: revCopy.id,
            expected: revCopy.assetFingerprint,
            actual: computedAssetFp,
            message: `Mesh or physics material digest changed for revision ${revCopy.label} (expected ${revCopy.assetFingerprint}, got ${computedAssetFp}). Re-verify replays.`,
          })
        } else if (revCopy.assetFingerprint !== computedAssetFp && currentAssets?.size) {
          mismatches.push({
            kind: 'asset_mismatch',
            revisionId: revCopy.id,
            expected: revCopy.assetFingerprint,
            actual: computedAssetFp,
            message: `Mesh or physics material digest changed for revision ${revCopy.label}. Re-verify replays.`,
          })
        }
      }
      revCopy.fingerprint = computedCanonFp
      const rev = deepFreeze(revCopy)
      this.revisions.set(rev.id, rev)
      const num = parseInt(String(rev.id).split('_').at(-1), 10)
      if (Number.isFinite(num)) this._seq = Math.max(this._seq, num)
    }

    for (const b of payload.branches) {
      if (!b?.id || !this.revisions.has(b.worldRevisionId)) {
        warnings.push(`Skipped branch ${b?.id || '(unknown)'} with missing revision reference.`)
        continue
      }
      const rev = this.revisions.get(b.worldRevisionId)
      const copy = clonePlain(b)
      // Resolve authoritative actorId / actorIndex
      let actorIndex = Number.isInteger(copy.actorIndex) ? copy.actorIndex : -1
      let actorId = copy.actorId ?? null
      if (actorId) {
        const idxById = rev.world.items.findIndex(o => o.id === actorId)
        if (idxById >= 0) actorIndex = idxById
      } else if (actorIndex >= 0 && rev.world.items[actorIndex]) {
        actorId = rev.world.items[actorIndex].id
      }
      // Preserve historical metrics separately and mark branch strictly UNVERIFIED until freshly replayed!
      const historical = copy.historicalMetrics || copy.predictedMetrics || null
      const node = deepFreeze({
        ...copy,
        actorId,
        actorIndex,
        worldFingerprint: rev.fingerprint,
        historicalMetrics: historical,
        predictedMetrics: null, // Never trust cached metrics before fresh replay!
        verificationStatus: 'unverified_saved',
        replayStatus: 'unverified',
        rateAgreement: 'not_checked',
        epistemicLabel: EPISTEMIC_LABELS.SIMULATED,
        mismatchDetails: null,
      })
      this.branches.set(node.id, node)
      this.branchOrder.push(node.id)
      const num = parseInt(String(node.id).split('_').at(-1), 10)
      if (Number.isFinite(num)) this._seq = Math.max(this._seq, num)
    }

    for (const e of payload.evidenceRecords || []) {
      const recCopy = clonePlain(e)
      const hasFullObs = recCopy.kind !== 'observation' || (
        Array.isArray(recCopy.payload?.timestampsSec) &&
        Array.isArray(recCopy.payload?.positions) &&
        recCopy.payload.timestampsSec.length >= 4
      )
      recCopy.needsRelink = !hasFullObs
      const rec = deepFreeze(recCopy)
      this.evidenceRecords.set(rec.id, rec)
      const num = parseInt(String(rec.id).split('_').at(-1), 10)
      if (Number.isFinite(num)) this._seq = Math.max(this._seq, num)
    }
    this.evidenceVersion = Number(payload.evidenceVersion || this.evidenceRecords.size || 0)

    if (payload.activeBranchId && this.branches.has(payload.activeBranchId)) {
      this.ui.activeBranchId = payload.activeBranchId
    } else {
      this.ui.activeBranchId = this.branchOrder[0] ?? null
    }
    if (payload.compareBranchId && this.branches.has(payload.compareBranchId)) {
      this.ui.compareBranchId = payload.compareBranchId
    }
    for (const pid of payload.pinnedBranchIds || []) {
      if (this.branches.has(pid)) this.ui.pinnedBranchIds.add(pid)
    }

    const active = this.getActiveBranch()
    const matchesKnownRev = curCanonFp && [...this.revisions.values()].some(r => r.fingerprint === curCanonFp)
    if (curCanonFp && active && !matchesKnownRev) {
      mismatches.push({
        kind: 'world_fingerprint_diff',
        branchId: active.id,
        expected: active.worldFingerprint,
        actual: curCanonFp,
        message: 'Loaded world differs canonically from every saved branch revision; branch revisions remain preserved.',
      })
    }

    this._tokenSeq += 1
    this._emit('session_imported', { warnings, mismatches })
    return { ok: mismatches.length === 0, warnings, mismatches, activeBranch: active }
  }
}

export function stripFuturesExtension(world) {
  if (!world?.context?.extensions?.futures) return world
  const copy = structuredClone(world)
  delete copy.context.extensions.futures
  return copy
}
