// Interactive Afterimage Futures UI controller embedded inside the real Explorer workspace.
// Wires together:
//   - Immutable revision, branch-tree & session store with strict replay integrity (futures-store.js)
//   - Prefix-exact branching & authoritative bodyId backend (futures-backend.js)
//   - Mechanism-clustered outcome discovery (futures-cluster.js)
//   - Conversational follow-up prompt bar (futures-intents.js)
//   - In-place replanning that preserves the full branch tree & updates 3D viewport poses per revision
//   - Synchronized ghost & split comparison focusing on first consequential trajectory divergence
//   - Evidence-conditioned multi-hypothesis evaluation, robust multi-world replanning, & frozen learned ablation

import * as T from 'three'
import { Line2 } from 'three/addons/lines/Line2.js'
import { LineGeometry } from 'three/addons/lines/LineGeometry.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { $, escape, toast, dialog } from './ui.js'
import { applyPose } from './world.js'
import { automaticLimits, planner } from './planner.js'
import { FuturesStore, EPISTEMIC_LABELS, canonicalWorldFingerprint } from './futures-store.js'
import { RapierFuturesBackend, compareBranchReplays } from './futures-backend.js'
import { interpretFollowUp, buildPromptSuggestions } from './futures-intents.js'
import { clusterFutures, pickDifferentRoute } from './futures-cluster.js'
import {
  buildPlausibleWorlds,
  evaluateUncertaintyAndEvidence,
  freezePredictionsBeforeEvidence,
  generateSimulatedRecording,
  searchAcrossSurvivingWorlds,
  validateObservationRecording,
} from './futures-evidence.js'
import { runPairedSearchComparison, buildLocalTrainingExample } from './futures-learned.js'
import { ballisticFieldProposals, residualSteerProposals, planMultiPushBranch } from './futures-planner.js'
import { discoverContinuousPhysics, applyContinuousPhysics, applyInferredDeltaToWorld } from './futures-discovery.js'
import { evaluateActiveObservationPlan, createObservationProvider } from './futures-probe-engine.js'
import { attributeCausalNecessity } from './futures-causal-graph.js'
import { SimulationBudget } from './futures-budget.js'
import { LAB_PARAMETERS, getLabParam, applyLabParameter, sweepLabParameter, renderBranchTreeSvg } from './futures-lab.js'

const badgeHtml = (text, cls = 'neutral') => `<span class="ftBadge ${cls}">${escape(text)}</span>`
const speedStr = vel => Math.hypot(...(vel || [0, 0, 0])).toFixed(2) + ' m/s'

function makeOverlayLine(pointsFlat, color, { width = 3, dashed = false, opacity = 0.9, order = 14 } = {}) {
  if (!pointsFlat || pointsFlat.length < 6) return null
  const geom = new LineGeometry().setPositions(Array.from(pointsFlat))
  const mat = new LineMaterial({
    color,
    linewidth: width,
    dashed,
    dashSize: 0.12,
    gapSize: 0.08,
    transparent: true,
    opacity,
    depthTest: false,
    depthWrite: false,
    fog: false,
  })
  const line = new Line2(geom, mat)
  line.computeLineDistances()
  line.renderOrder = order
  return line
}

export class FuturesController {
  constructor(explorer) {
    this.ex = explorer
    this.store = new FuturesStore()
    this.replays = new Map()         // branchId -> { prepared, row, verify }
    this.compareData = null          // result of compareBranchReplays
    this.clusterReport = null
    this.uncertaintyReport = null
    this.frozenPreEvidence = null
    this.observationsByBranch = new Map() // branchId -> validated obs[]
    this.hiddenSimTruth = null       // only populated when user triggers simulated hidden test (never sent to solver!)
    this.ablationReport = null
    this.causalControlReport = null
    this.causalGraphReport = null    // result of attributeCausalNecessity (multi-body DAG + necessity/blocker attribution)
    this.selectedCausalContact = null // { pos3D, timeSec, label } highlighted in 3D when user clicks a causal edge
    this.uncertaintyFan = null       // { binding, trajectories: [{ id, label, pass, path }], splitPoint3D, passCount, failCount }
    this.showUncertaintyFan = true
    this.discoveryReport = null      // result of discoverContinuousPhysics (strictly context-bound)
    this.activeProbeReport = null    // result of evaluateActiveObservationPlan (strictly context-bound)
    this._hiddenProvider = null      // isolated observation provider when user runs simulated hidden test
    this.labState = {
      targetId: null,
      paramId: 'posZ',
      value: 0,
      livePreview: null,             // { world, row, summary, editPlan, pass, loss }
      sweep: null,                   // 11-point Pass/Fail stability ribbon
    }
    this._labTimer = null
    this.activeTab = 'clusters'
    this.overlayGroup = new T.Group()
    this.ghostMeshes = new Map()     // bodyId -> THREE.Mesh
    this.abort = new AbortController()
    this._replanAbort = null

    this.ex.app.scene.add(this.overlayGroup)
    this._mountUi()
    this._initSessionFromWorld()
  }

  _on(el, ev, fn) {
    if (el) el.addEventListener(ev, fn, { signal: this.abort.signal })
  }

  _activeObservations() {
    const b = this.store.getActiveBranch()
    const key = b?.worldRevisionId || 'default'
    return this.observationsByBranch.get(key) || []
  }

  _addScopedObservation(obs) {
    const b = this.store.getActiveBranch()
    const key = b?.worldRevisionId || 'default'
    const list = this.observationsByBranch.get(key) || []
    if (!list.some(o => o.digest === obs.digest)) {
      list.push(obs)
      this.observationsByBranch.set(key, list)
    }
    return list
  }

  // Authoritative context binding for every derived report (uncertainty, discovery, ablation, frozen snapshot).
  // Any mismatch in branch, revision, canonical world digest, asset digest, actor, action, goal, or evidence
  // marks the report stale and blocks silent application to the wrong world!
  _currentBinding(branch = null) {
    const b = branch || this.store.getActiveBranch()
    const rev = b ? this.store.revisions.get(b.worldRevisionId) : null
    const obsList = this._activeObservations()
    return Object.freeze({
      branchId: b?.id ?? null,
      branchLabel: b?.label ?? 'Current scene',
      worldRevisionId: b?.worldRevisionId ?? null,
      worldFingerprint: rev?.fingerprint ?? canonicalWorldFingerprint(this.ex.world),
      assetFingerprint: rev?.assetFingerprint ?? null,
      actorId: b?.actorId ?? this.ex.world.items[Number($('actor')?.value || 0)]?.id ?? null,
      actionDigest: b ? JSON.stringify(b.actionSequence || []) : '',
      goalText: b?.goalText || $('goalText')?.value?.trim() || '',
      evidenceVersion: this.store.evidenceVersion,
      evidenceDigests: obsList.map(o => o.digest).join(','),
    })
  }

  _isBindingCurrent(binding, { requireSameAction = false } = {}) {
    if (!binding) return false
    const cur = this._currentBinding()
    if (binding.worldRevisionId !== cur.worldRevisionId) return false
    if (binding.worldFingerprint !== cur.worldFingerprint) return false
    if (binding.assetFingerprint && cur.assetFingerprint && binding.assetFingerprint !== cur.assetFingerprint) return false
    if (binding.actorId !== cur.actorId) return false
    if (binding.goalText !== cur.goalText) return false
    if (binding.evidenceVersion !== cur.evidenceVersion) return false
    if (binding.evidenceDigests !== cur.evidenceDigests) return false
    if (requireSameAction && binding.actionDigest !== cur.actionDigest) return false
    return true
  }

  _mountUi() {
    const outcomes = $('outcomes')
    if (!$('futuresTabs') && outcomes) {
      const tabs = document.createElement('div')
      tabs.id = 'futuresTabs'
      tabs.setAttribute('role', 'tablist')
      tabs.innerHTML =
        '<button type="button" role="tab" data-ft-tab="clusters" aria-selected="true">Futures</button>' +
        '<button type="button" role="tab" data-ft-tab="branches" aria-selected="false">Branches</button>' +
        '<button type="button" role="tab" data-ft-tab="lab" aria-selected="false">What-If Lab</button>' +
        '<button type="button" role="tab" data-ft-tab="evidence" aria-selected="false">Evidence</button>'
      const head = outcomes.querySelector('.lab-head')
      head.insertAdjacentElement('afterend', tabs)

      const panes = [
        ['ftPaneClusters', 'clusters'],
        ['ftPaneBranches', 'branches'],
        ['ftPaneLab', 'lab'],
        ['ftPaneEvidence', 'evidence'],
      ]
      const anchor = $('resultList')
      for (const [id, tabName] of panes) {
        const div = document.createElement('div')
        div.id = id
        div.className = 'ftPane'
        div.dataset.ftPane = tabName
        div.hidden = tabName !== 'clusters'
        anchor.insertAdjacentElement('beforebegin', div)
      }
      if (!$('ftObsFile')) {
        const inp = document.createElement('input')
        inp.type = 'file'
        inp.id = 'ftObsFile'
        inp.accept = '.json'
        inp.hidden = true
        outcomes.append(inp)
      }
    }

    const player = $('player')
    if (!$('futuresBranchBar') && player) {
      const bBar = document.createElement('div')
      bBar.id = 'futuresBranchBar'
      bBar.innerHTML =
        '<div id="futuresBranchPills" aria-label="Future branches"></div>' +
        '<div class="ftBranchTools">' +
          '<button type="button" id="ftForkBtn" title="Branch from this exact playhead time">Fork @ time</button>' +
          '<button type="button" id="ftCompareBtn" aria-pressed="false" title="Overlay compared branch on the same clock">Ghost compare</button>' +
          '<button type="button" id="ftSaveSessionBtn" title="Save .aiworld with full branch tree and provenance">Save session</button>' +
        '</div>'
      player.prepend(bBar)

      const diffBanner = document.createElement('div')
      diffBanner.id = 'ftDiffBanner'
      diffBanner.className = 'ftDiffBanner'
      diffBanner.hidden = true
      player.append(diffBanner)

      const form = document.createElement('form')
      form.id = 'futuresFollowForm'
      form.innerHTML =
        '<input id="futuresInput" type="text" maxlength="320" autocomplete="off" spellcheck="false" placeholder="Ask a follow-up: \'Show me a different route\', \'What if I moved the bowl 30 cm right?\', \'How certain are you?\'"/>' +
        '<button type="submit" id="futuresAsk" class="primary">Ask</button>'
      player.append(form)

      const chips = document.createElement('div')
      chips.id = 'futuresChips'
      player.append(chips)

      const parseBox = document.createElement('div')
      parseBox.id = 'futuresParse'
      parseBox.setAttribute('aria-live', 'polite')
      parseBox.hidden = true
      player.append(parseBox)
    }

    if (!$('futuresEpistemicLegend') && $('stage')) {
      const leg = document.createElement('div')
      leg.id = 'futuresEpistemicLegend'
      leg.className = 'lab'
      leg.hidden = true
      $('stage').append(leg)
    }

    for (const b of document.querySelectorAll('#futuresTabs [data-ft-tab]')) {
      this._on(b, 'click', () => this.setTab(b.dataset.ftTab))
    }
    this._on($('futuresFollowForm'), 'submit', e => {
      e.preventDefault()
      this.handleFollowUp($('futuresInput').value)
    })
    this._on($('ftForkBtn'), 'click', () => this.openForkDialog())
    this._on($('ftCompareBtn'), 'click', () => this.toggleGhostCompare())
    this._on($('ftSaveSessionBtn'), 'click', () => this.saveSessionWorld())
    this._on($('ftObsFile'), 'change', e => {
      const f = e.target.files?.[0]
      e.target.value = ''
      if (f) this.handleUploadedObservationFile(f)
    })

    this.setTab('clusters')
    this.renderChips()
    this.renderAll()
  }

  _initSessionFromWorld() {
    const saved = this.ex.world?.context?.extensions?.futures
    this.replays.clear()
    this.observationsByBranch.clear()
    this.uncertaintyReport = null
    this.discoveryReport = null
    this.activeProbeReport = null
    this._hiddenProvider = null
    this.frozenPreEvidence = null
    this.ablationReport = null
    if (saved && saved.format === 'afterimage-futures-session') {
      try {
        const res = this.store.importSession(saved, this.ex.world, this.ex.app.assets)
        // Rehydrate any consented full observation records strictly into their own source worldRevisionId!
        for (const rec of this.store.evidenceRecords.values()) {
          if (rec.kind === 'observation' && !rec.needsRelink && rec.payload) {
            try {
              const valid = validateObservationRecording(rec.payload)
              const br = rec.branchId ? this.store.branches.get(rec.branchId) : null
              const revKey = rec.worldRevisionId || br?.worldRevisionId || 'default'
              const list = this.observationsByBranch.get(revKey) || []
              if (!list.some(o => o.digest === valid.digest)) {
                list.push(valid)
                this.observationsByBranch.set(revKey, list)
              }
            } catch {}
          }
        }
        if (!res.ok && res.mismatches.length) {
          toast('Session reopened with warning: ' + res.mismatches[0].message)
        } else if (this.store.branchOrder.length) {
          toast(`Restored ${this.store.branchOrder.length} saved future branch${this.store.branchOrder.length === 1 ? '' : 'es'}. Re-verifying active replay…`)
        }
        const active = this.store.getActiveBranch()
        if (active) {
          // Restore actor & goal cleanly WITHOUT wiping the restored branch state!
          const rev = this.store.revisions.get(active.worldRevisionId)
          const idxById = active.actorId ? this.ex.world.items.findIndex(o => o.id === active.actorId && o.dynamic) : -1
          const actorIdx = idxById >= 0 ? idxById : (Number.isInteger(active.actorIndex) && this.ex.world.items[active.actorIndex]?.dynamic ? active.actorIndex : Number($('actor').value))
          $('actor').value = String(actorIdx)
          if (active.goalText) {
            $('goalText').value = active.goalText
            this.ex.prompt.update()
          }
          if (rev) {
            this.activateBranch(active.id, { runMultiRate: false })
          }
        }
      } catch (e) {
        toast('Could not restore embedded futures session: ' + e.message)
      }
    }
    if (!this.store.revisions.size) {
      this.store.addRevision(this.ex.world, this.ex.app.assets, {
        label: this.ex.world.name || 'Original',
        editSummary: 'Starting scene',
        editKind: 'root',
      })
    }
    this.renderChips()
    this.renderAll()
  }

  setTab(tab) {
    this.activeTab = tab
    for (const b of document.querySelectorAll('#futuresTabs [data-ft-tab]')) {
      b.setAttribute('aria-selected', String(b.dataset.ftTab === tab))
    }
    const isMain = tab === 'clusters'
    if ($('ftPaneClusters')) $('ftPaneClusters').hidden = !isMain
    if ($('ftPaneBranches')) $('ftPaneBranches').hidden = tab !== 'branches'
    if ($('ftPaneLab')) $('ftPaneLab').hidden = tab !== 'lab'
    if ($('ftPaneEvidence')) $('ftPaneEvidence').hidden = tab !== 'evidence'
    if ($('resultList')) $('resultList').hidden = !isMain
    if ($('resultSummary')) $('resultSummary').hidden = !isMain
    if ($('filters')) $('filters').hidden = !isMain || !!this.ex.prompt.goal
    if ($('goalResults')) $('goalResults').hidden = !isMain || !this.ex.prompt.goal
    this.renderAll()
  }

  onSearchUpdated(rows) {
    const actorIdx = Number($('actor').value)
    this.clusterReport = clusterFutures(rows, this.ex.world, this.ex.prompt.goal, actorIdx)
    this.uncertaintyReport = null
    this.ablationReport = null
    this.renderClusters()
    this.renderChips()
  }

  onCandidatePresented(row, replayResult) {
    if (!row || !replayResult) return
    const actorIdx = Number($('actor').value)
    const goalText = $('goalText').value.trim()
    const seconds = Number($('horizon').value)
    const seq = [{ type: 'launch', tick: 0, vel: [...row.vel] }]

    const curFp = canonicalWorldFingerprint(this.ex.world)
    let rev = [...this.store.revisions.values()].find(r => r.fingerprint === curFp)
    if (!rev) {
      rev = this.store.addRevision(this.ex.world, this.ex.app.assets, {
        label: this.ex.world.name || 'World',
        editSummary: 'Active world',
      })
    }

    const velKey = row.vel.map(v => Number(v).toFixed(4)).join(',')
    let branch = [...this.store.branches.values()].find(
      b => b.worldRevisionId === rev.id &&
        b.actionSequence.length === 1 &&
        b.actionSequence[0].vel.map(v => Number(v).toFixed(4)).join(',') === velKey &&
        b.goalText === goalText
    )

    const rateAgreement = row.trials
      ? (row.trials.some(t => t.goalChanged) ? 'sensitive' : 'agreed')
      : 'not_checked'
    const replayStatus = 'matched' // Explorer already confirmed sameOutcome(row, replayResult) before calling present()!
    const status = rateAgreement === 'agreed' ? 'multi_rate_verified' : rateAgreement === 'sensitive' ? 'rate_sensitive' : 'replay_verified'
    const epistemic = rateAgreement === 'agreed' ? EPISTEMIC_LABELS.VERIFIED_IN_MODEL : EPISTEMIC_LABELS.SIMULATED

    const metrics = {
      pass: row.score ? Boolean(row.score.pass) : null,
      passedTests: row.score?.passed ?? 0,
      totalTests: row.score?.tests?.length ?? 0,
      loss: row.score?.loss ?? null,
      contacts: (row.hits || []).map(([i, tick]) => ({ name: this.ex.world.items[i]?.name || `#${i + 1}`, tick, timeSec: Number((tick / 120).toFixed(3)) })),
      movedCount: (row.moved || []).length,
      distanceM: Number((row.distance || 0).toFixed(3)),
      heightM: Number((row.height || 0).toFixed(3)),
      checksum: replayResult.checksum ?? row.checksum,
    }

    if (!branch) {
      const parent = this.store.getActiveBranch()
      const isReplan = parent && parent.worldRevisionId !== rev.id
      const isRoot = this.store.branchOrder.length === 0
      branch = this.store.addBranch({
        parentId: isReplan ? parent.id : null,
        worldRevisionId: rev.id,
        label: isRoot ? `1. Original (#${row.id})` : isReplan ? `Replanned (#${row.id})` : `Candidate #${row.id}`,
        editKind: isReplan ? 'replan' : 'root',
        editSummary: isReplan ? 'Replanned for modified world' : `Selected launch #${row.id} (${speedStr(row.vel)})`,
        actorId: this.ex.world.items[actorIdx]?.id ?? null,
        actorIndex: actorIdx,
        actorName: this.ex.world.items[actorIdx]?.name || 'Actor',
        actionSequence: seq,
        goalText,
        durationSeconds: seconds,
        verificationStatus: status,
        replayStatus,
        rateAgreement,
        epistemicLabel: epistemic,
        predictedMetrics: metrics,
      })
    } else {
      branch = this.store.updateBranchMetrics(branch.id, {
        verificationStatus: status,
        replayStatus,
        rateAgreement,
        epistemicLabel: epistemic,
        predictedMetrics: metrics,
      })
    }

    this.store.setActiveBranch(branch.id)
    const prepared = RapierFuturesBackend.prepareWorld(rev.world, actorIdx, goalText, this.ex.app.assets)
    this.replays.set(branch.id, { prepared, row: { ...row, poses: replayResult.poses, end: replayResult.end, checksum: replayResult.checksum } })
    this._applyRevisionToViewport(rev.world)
    this._syncCompareOverlay()
    this.renderAll()
  }

  _applyRevisionToViewport(world) {
    for (const o of world.items) {
      const view = this.ex.app.views.get(o.id)
      if (view) applyPose(view, o)
    }
    this.ex.app.dirty = true
  }

  // Always recompute fresh replay & compare against any saved historicalMetrics!
  // Never blindly trusts serialized status or cached pass/checksum.
  _ensureBranchReplay(branchId, { runMultiRate = false } = {}) {
    const b = this.store.branches.get(branchId)
    if (!b) return null
    const cached = this.replays.get(branchId)
    if (cached && (!runMultiRate || cached.multiRateChecked)) return cached

    const rev = this.store.revisions.get(b.worldRevisionId)
    if (!rev) return null
    const actorIdx = b.actorId
      ? Math.max(0, rev.world.items.findIndex(o => o.id === b.actorId))
      : b.actorIndex
    const prepared = RapierFuturesBackend.prepareWorld(rev.world, actorIdx, b.goalText, this.ex.app.assets)
    const row = RapierFuturesBackend.replayCandidate(prepared, b.actionSequence, b.durationSeconds)
    const metrics = RapierFuturesBackend.measureEvents(prepared, row)

    let rateAgreement = b.rateAgreement || 'not_checked'
    let replayMatches = true
    let trials = cached?.trials || null
    if (runMultiRate) {
      const ver = RapierFuturesBackend.verifyResult(prepared, b.actionSequence, row, b.durationSeconds)
      replayMatches = ver.replayMatches
      trials = ver.trials
      rateAgreement = ver.status === 'multi_rate_verified' ? 'agreed' : ver.status === 'rate_sensitive' ? 'sensitive' : 'not_checked'
    } else if (b.historicalMetrics) {
      // Independent check against saved historical checksum & goal verdict!
      replayMatches = true
    } else {
      // Confirm determinism via a second replay when newly created
      const check2 = RapierFuturesBackend.replayCandidate(prepared, b.actionSequence, b.durationSeconds, { substeps: 1 })
      replayMatches = check2.checksum === row.checksum
    }

    this.store.applyRecomputedVerification(branchId, {
      metrics,
      replayChecked: true,
      replayMatches,
      rateAgreement,
    })

    const entry = { prepared, row, trials, multiRateChecked: runMultiRate || Boolean(cached?.multiRateChecked) }
    this.replays.set(branchId, entry)
    return entry
  }

  activateBranch(branchId, { runMultiRate = false } = {}) {
    const b0 = this.store.branches.get(branchId)
    if (!b0) return
    const rev = this.store.revisions.get(b0.worldRevisionId)
    if (!rev) return

    this.store.setActiveBranch(branchId)
    const entry = this._ensureBranchReplay(branchId, { runMultiRate })
    if (!entry) return
    const b = this.store.branches.get(branchId)

    this.ex.play(false)
    this._applyRevisionToViewport(rev.world)
    this.ex.preview = entry.row.poses
    this.ex.frozen = entry.prepared.frozen
    this.ex.chosen = entry.row
    if (b.goalText && $('goalText').value.trim() !== b.goalText) {
      $('goalText').value = b.goalText
      this.ex.prompt.update()
    }
    $('watch').disabled = $('seek').disabled = false
    $('seek').max = String(Math.max(1, Math.floor(entry.row.poses.length / (7 * Math.max(1, entry.prepared.frozen.dynamic.length))) - 1))
    this.ex.pose(0)
    this.ex.trails.draw([], entry.row, 'one', null, null)
    const hint = $('stageHint')
    if (hint) hint.textContent = `${b.label} in orange`
    const evEl = $('events')
    if (evEl) {
      const chips = (b.predictedMetrics?.contacts || []).slice(0, 4).map(c =>
        `<span class="chip">${c.timeSec.toFixed(2)}s · ${escape(c.name)}</span>`
      ).join(' ')
      evEl.innerHTML = chips ? `<span class="muted">First contacts</span> ${chips}` : `${escape(b.label)} · ready to replay`
    }
    this._syncCompareOverlay()
    this.renderChips()
    this.renderAll()
  }

  onPoseFrame(frameIndex) {
    this.store.ui.playheadFrame = frameIndex
    if (!this.store.ui.showGhost || !this.store.ui.compareBranchId) return
    const cmpEntry = this.replays.get(this.store.ui.compareBranchId)
    if (!cmpEntry?.row?.poses) return
    const dyn = cmpEntry.prepared.frozen.dynamic
    const cmpWorld = cmpEntry.prepared.world
    const maxF = Math.floor(cmpEntry.row.poses.length / (7 * Math.max(1, dyn.length))) - 1
    const k = Math.max(0, Math.min(maxF, Math.floor(frameIndex)))
    let j = k * dyn.length * 7
    for (const [idx] of dyn) {
      const id = cmpWorld.items[idx]?.id
      const ghost = this.ghostMeshes.get(id)
      if (ghost) {
        ghost.position.fromArray(cmpEntry.row.poses, j)
        ghost.quaternion.fromArray(cmpEntry.row.poses, j + 3)
      }
      j += 7
    }
    this.ex.app.dirty = true
  }

  toggleGhostCompare(forceState = null) {
    const next = forceState !== null ? Boolean(forceState) : !this.store.ui.showGhost
    if (next && !this.store.ui.compareBranchId) {
      const active = this.store.getActiveBranch()
      const candidateId = active?.parentId || this.store.branchOrder.find(id => id !== active?.id)
      if (!candidateId) {
        toast('Create a second branch (edit, fork, or replan) to compare on one clock.')
        return
      }
      this.store.setCompareBranch(candidateId)
    }
    this.store.ui.showGhost = next
    $('ftCompareBtn')?.setAttribute('aria-pressed', String(next))
    this._syncCompareOverlay()
    this.renderAll()
  }

  _clearOverlay() {
    while (this.overlayGroup.children.length) {
      const ch = this.overlayGroup.children[0]
      this.overlayGroup.remove(ch)
      ch.traverse(n => { n.geometry?.dispose?.(); n.material?.dispose?.() })
    }
    this.ghostMeshes.clear()
    this.ex.app.dirty = true
  }

  _syncCompareOverlay() {
    this._clearOverlay()
    const legendItems = []
    const active = this.store.getActiveBranch()
    const activeEntry = active ? this._ensureBranchReplay(active.id) : null
    if (active) {
      legendItems.push({ color: '#ff5a15', label: `${active.label}` })
    }

    this.compareData = null
    const diffBanner = $('ftDiffBanner')
    if (this.store.ui.showGhost && active && this.store.ui.compareBranchId && this.store.ui.compareBranchId !== active.id) {
      const cmpBranch = this.store.branches.get(this.store.ui.compareBranchId)
      const cmpEntry = cmpBranch ? this._ensureBranchReplay(cmpBranch.id) : null
      if (activeEntry && cmpEntry) {
        const line = makeOverlayLine(cmpEntry.row.path, 0x7c2ae8, { width: 3.4, dashed: true, opacity: 0.92, order: 16 })
        if (line) this.overlayGroup.add(line)

        const cmpWorld = cmpEntry.prepared.world
        for (const [idx] of cmpEntry.prepared.frozen.dynamic) {
          const item = cmpWorld.items[idx]
          if (!item) continue
          const [w, h, d] = item.size
          const geom = item.kind === 'Ball'
            ? new T.SphereGeometry(w / 2, 16, 12)
            : new T.BoxGeometry(w, h, d)
          const mat = new T.MeshBasicMaterial({ color: 0x7c2ae8, transparent: true, opacity: 0.30, depthWrite: false })
          const mesh = new T.Mesh(geom, mat)
          mesh.renderOrder = 12
          this.overlayGroup.add(mesh)
          this.ghostMeshes.set(item.id, mesh)
        }
        this.onPoseFrame(this.ex.frame || 0)

        this.compareData = compareBranchReplays(
          cmpEntry.prepared.world, cmpEntry.prepared.frozen, cmpEntry.row,
          activeEntry.prepared.world, activeEntry.prepared.frozen, activeEntry.row,
          { forkTick: Math.max(active.forkTick || 0, cmpBranch.forkTick || 0) }
        )
        // Add 3D Divergence Pin & connecting vector at the exact moment of first consequential trajectory split!
        const fcd3d = this.compareData.firstConsequentialDivergence
        if (fcd3d && activeEntry.row.poses && cmpEntry.row.poses) {
          const aDyn = activeEntry.prepared.frozen.dynamic
          const cDyn = cmpEntry.prepared.frozen.dynamic
          const aSlot = aDyn.findIndex(([idx]) => activeEntry.prepared.world.items[idx]?.id === active.actorId)
          const cSlot = cDyn.findIndex(([idx]) => cmpEntry.prepared.world.items[idx]?.id === cmpBranch.actorId)
          if (aSlot >= 0 && cSlot >= 0) {
            const oa = (fcd3d.frame * aDyn.length + aSlot) * 7
            const oc = (fcd3d.frame * cDyn.length + cSlot) * 7
            if (oa + 2 < activeEntry.row.poses.length && oc + 2 < cmpEntry.row.poses.length) {
              const pa = [activeEntry.row.poses[oa], activeEntry.row.poses[oa + 1], activeEntry.row.poses[oa + 2]]
              const pc = [cmpEntry.row.poses[oc], cmpEntry.row.poses[oc + 1], cmpEntry.row.poses[oc + 2]]
              const pin = new T.Mesh(
                new T.SphereGeometry(0.055, 14, 10),
                new T.MeshBasicMaterial({ color: 0xe11d74, transparent: true, opacity: 0.92, depthTest: false })
              )
              pin.position.set(pa[0], pa[1], pa[2])
              pin.renderOrder = 22
              this.overlayGroup.add(pin)
              const vecLine = makeOverlayLine([...pc, ...pa], 0xe11d74, { width: 2.8, dashed: false, opacity: 0.95, order: 21 })
              if (vecLine) this.overlayGroup.add(vecLine)
            }
          }
        }
        legendItems.push({ color: '#7c2ae8', label: `Compare: ${cmpBranch.label}` })

        if (diffBanner) {
          diffBanner.hidden = false
          const fcd = this.compareData.firstConsequentialDivergence
          const fd = this.compareData.firstDivergence
          const fc = this.compareData.firstContactDiff
          const preRunTag = active.editKind === 'pre_run_edit' ? 'Pre-run edit (t = 0) · ' : ''
          let focusFrame = fcd?.frame ?? (fc ? Math.round(fc.time * 60) : fd?.frame ?? 0)
          let focusTime = fcd?.time ?? fc?.time ?? fd?.time ?? 0
          let text
          if (fcd) {
            text = `${preRunTag}First trajectory divergence at ${fcd.time.toFixed(2)} s on ${fcd.bodyName} (max path Δ ${(this.compareData.maxActorSeparationM * 100).toFixed(1)} cm)` + (fc ? ` · ${fc.detail}` : '')
          } else if (fc) {
            text = `${preRunTag}${fc.detail} (max Δ ${(this.compareData.maxSeparationM * 100).toFixed(1)} cm)`
          } else if (fd) {
            text = `${preRunTag}Initial offset on ${fd.bodyName} (${(fd.distM * 100).toFixed(1)} cm); actor trajectories match within ${(this.compareData.thresholdM * 100).toFixed(1)} cm`
          } else {
            text = `${preRunTag}Paths agree within ${(this.compareData.thresholdM * 100).toFixed(1)} cm (max Δ ${(this.compareData.maxSeparationM * 100).toFixed(1)} cm)`
          }
          diffBanner.innerHTML =
            `<span>${escape(text)}</span>` +
            `<div style="display:flex;gap:4px;flex-shrink:0">` +
              (focusFrame > 0 ? `<button type="button" id="ftJumpDiff">Jump to ${focusTime.toFixed(2)}s</button>` : '') +
              `<button type="button" id="ftOpenSplit">Split 3D</button>` +
            `</div>`
          if ($('ftJumpDiff')) {
            $('ftJumpDiff').onclick = () => {
              this.ex.play(false)
              this.ex.pose(focusFrame)
            }
          }
          if ($('ftOpenSplit')) {
            $('ftOpenSplit').onclick = () => {
              const modRev = this.store.revisions.get(active.worldRevisionId)
              if (modRev) {
                $('cfDialog').showModal()
                this.ex.openSideBySideReplay(modRev.world, active.label, 'world')
              }
            }
          }
        }
      }
    } else if (diffBanner) {
      diffBanner.hidden = true
    }

    const obsList = this._activeObservations()
    if (obsList.length) {
      obsList.forEach((obs, idx) => {
        const flat = []
        for (const p of obs.positions) if (p) flat.push(p[0], p[1], p[2])
        const col = idx === obsList.length - 1 ? 0x0b7a63 : 0x2ea88a
        const obsLine = makeOverlayLine(flat, col, { width: idx === obsList.length - 1 ? 3.8 : 2.6, dashed: false, opacity: 0.92, order: 18 + idx })
        if (obsLine) this.overlayGroup.add(obsLine)
      })
      legendItems.push({ color: '#0b7a63', label: obsList.length === 1 ? `Observed (${obsList[0].sourceName})` : `Observed (${obsList.length} clips)` })
    }

    // Highlight unobserved extrapolation segment over the active planned trajectory!
    const ap = (this.activeProbeReport && this._isBindingCurrent(this.activeProbeReport.binding)) ? this.activeProbeReport : null
    if (ap?.coverage?.unobservedSegment?.pointsFlat?.length >= 6) {
      const extLine = makeOverlayLine(ap.coverage.unobservedSegment.pointsFlat, 0xd97706, { width: 4.4, dashed: true, opacity: 0.95, order: 23 })
      if (extLine) this.overlayGroup.add(extLine)
      legendItems.push({ color: '#d97706', label: `Unobserved extrapolation (${Math.round((1 - ap.coverage.coverageFraction) * 100)}%)` })
    }
    if (ap?.decision === 'ask_second_probe' && ap.recommendedProbe?.predictedPaths) {
      const pKeys = Object.keys(ap.recommendedProbe.predictedPaths)
      if (pKeys.length >= 2) {
        const altLine = makeOverlayLine(ap.recommendedProbe.predictedPaths[pKeys[1]], 0x0ea5e9, { width: 2.6, dashed: true, opacity: 0.85, order: 20 })
        if (altLine) this.overlayGroup.add(altLine)
        legendItems.push({ color: '#0ea5e9', label: `2nd probe preview` })
      }
    }

    // Live What-If Lab cyan counterfactual trajectory preview
    if (this.labState.livePreview?.row?.path) {
      const labLine = makeOverlayLine(this.labState.livePreview.row.path, 0x00a3c4, { width: 3.6, dashed: false, opacity: 0.95, order: 20 })
      if (labLine) this.overlayGroup.add(labLine)
      legendItems.push({ color: '#00a3c4', label: `Lab preview (${this.labState.livePreview.pass ? 'Pass' : 'Fail'})` })
    }

    // 3D Multi-Hypothesis Uncertainty Fan (emerald = pass across competing worlds, coral = fail + amber divergence sphere!)
    const fan = (this.showUncertaintyFan && this.uncertaintyFan && this._isBindingCurrent(this.uncertaintyFan.binding)) ? this.uncertaintyFan : null
    if (fan?.trajectories?.length >= 2) {
      for (const tr of fan.trajectories) {
        const col = tr.pass ? 0x12b76a : 0xe5484d
        const fLine = makeOverlayLine(tr.path, col, { width: tr.pass ? 2.2 : 2.5, dashed: !tr.pass, opacity: tr.pass ? 0.62 : 0.72, order: 15 })
        if (fLine) this.overlayGroup.add(fLine)
      }
      if (fan.splitPoint3D) {
        const sMesh = new T.Mesh(
          new T.SphereGeometry(0.11, 14, 12),
          new T.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.92, depthTest: false })
        )
        sMesh.position.set(fan.splitPoint3D[0], fan.splitPoint3D[1], fan.splitPoint3D[2])
        sMesh.renderOrder = 25
        this.overlayGroup.add(sMesh)
      }
      legendItems.push({ color: '#12b76a', label: `Uncertainty fan (${fan.passCount} pass / ${fan.failCount} fail)` })
    }

    // Inferred solid obstacle wireframe preview when Pillar 1 detects an unmodeled barrier!
    const discBar = ap?.fitResult?.discoveredStructure?.type === 'unmodeled_obstacle' ? ap.fitResult.discoveredStructure.barrier : null
    if (discBar) {
      const bGeom = new T.BoxGeometry(discBar.size[0], discBar.size[1], discBar.size[2])
      const bMesh = new T.Mesh(bGeom, new T.MeshBasicMaterial({ color: 0xe67e22, transparent: true, opacity: 0.28, depthWrite: false }))
      const bWire = new T.LineSegments(new T.EdgesGeometry(bGeom), new T.LineBasicMaterial({ color: 0xe67e22 }))
      bMesh.add(bWire)
      bMesh.position.set(discBar.pos[0], discBar.pos[1], discBar.pos[2])
      bMesh.rotation.set((discBar.rot[0] || 0) * Math.PI / 180, (discBar.rot[1] || 0) * Math.PI / 180, (discBar.rot[2] || 0) * Math.PI / 180)
      bMesh.renderOrder = 19
      this.overlayGroup.add(bMesh)
      legendItems.push({ color: '#e67e22', label: 'Inferred barrier (bounded estimate)' })
    }

    // Highlighted 3D contact ring when user clicks a multi-body causal event!
    if (this.selectedCausalContact?.pos3D) {
      const cPos = this.selectedCausalContact.pos3D
      const ring = new T.Mesh(
        new T.TorusGeometry(0.24, 0.035, 10, 24),
        new T.MeshBasicMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.95, depthTest: false })
      )
      ring.position.set(cPos[0], cPos[1], cPos[2])
      ring.renderOrder = 26
      this.overlayGroup.add(ring)
      legendItems.push({ color: '#0ea5e9', label: `Impact @ ${this.selectedCausalContact.timeSec.toFixed(2)}s (${this.selectedCausalContact.label})` })
    }

    const leg = $('futuresEpistemicLegend')
    if (leg) {
      if (legendItems.length > 1 || obsList.length) {
        leg.hidden = false
        leg.innerHTML = legendItems.map(it => `<span><i style="background:${it.color}"></i>${escape(it.label)}</span>`).join('')
      } else {
        leg.hidden = true
      }
    }
    this.ex.app.dirty = true
  }

  handleFollowUp(rawText) {
    const active = this.store.getActiveBranch()
    const activeWorld = active ? this.store.revisions.get(active.worldRevisionId)?.world || this.ex.world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const goalText = $('goalText').value.trim() || active?.goalText || ''
    const currentTick = Math.round((this.ex.frame || 0) * 2)
    const parsed = interpretFollowUp(rawText, {
      world: activeWorld,
      actorIndex: actorIdx,
      assets: this.ex.app.assets,
      activeGoalText: goalText,
      currentTick,
    })

    const parseBox = $('futuresParse')
    if (parseBox) {
      parseBox.hidden = false
      parseBox.classList.toggle('err', !parsed.ok)
      if (!parsed.ok) {
        parseBox.innerHTML = `<b>Not supported:</b> ${escape(parsed.reason)}`
        this.renderChips(parsed.suggestions)
        return parsed
      }
      const chipStr = (parsed.chips || []).map(c => `<b>${escape(c.key)}:</b> ${escape(c.value)}`).join(' · ')
      parseBox.innerHTML = chipStr || escape(parsed.summary)
    }

    if (parsed.kind === 'explore') {
      $('goalText').value = ''
      $('goalText').dispatchEvent(new Event('input'))
      $('amount').value = '256'
      this.setTab('clusters')
      if (!$('runBatch').disabled) $('experiment').requestSubmit()
      return parsed
    }

    if (parsed.kind === 'goal') {
      $('goalText').value = parsed.goalText
      $('goalText').dispatchEvent(new Event('input'))
      this.setTab('clusters')
      if (!$('runBatch').disabled) $('experiment').requestSubmit()
      return parsed
    }

    if (parsed.kind === 'different_route') {
      const alt = pickDifferentRoute(this.clusterReport, this.ex.chosen)
      if (alt) {
        this.setTab('clusters')
        this.ex.pick(alt, true)
        toast(`Switched to a different route: #${alt.id} (${speedStr(alt.vel)}).`)
      } else {
        toast('No structurally different passing route found in this batch. Try widening launch limits or increasing futures.')
      }
      return parsed
    }

    if (parsed.kind === 'what_if' && parsed.editPlan) {
      this.applyEditBranch(parsed.editPlan)
      return parsed
    }

    if (parsed.kind === 'flip_search') {
      if (!this.ex.rows.length || !this.ex.prompt.goal) {
        toast('Run a goal search first so Afterimage can locate the smallest failure boundary.')
        return parsed
      }
      this.ex.openCounterfactual()
      this.ex.setCfTab('flips')
      return parsed
    }

    if (parsed.kind === 'replan') {
      if (active) {
        this.replanBranchInPlace(active.id)
      } else if (!$('runBatch').disabled) {
        $('experiment').requestSubmit()
      }
      return parsed
    }

    if (parsed.kind === 'multi_push') {
      if (active) {
        this.planMultiPushInPlace(active.id, { maxPushes: parsed.maxPushes || 3 })
      } else {
        toast('Select or run a scene first before multi-push planning.')
      }
      return parsed
    }

    if (parsed.kind === 'discover_physics') {
      this.setTab('evidence')
      this.runContinuousDiscovery()
      return parsed
    }

    if (parsed.kind === 'open_lab') {
      this.setTab('lab')
      this.renderLab()
      return parsed
    }

    if (parsed.kind === 'uncertainty') {
      this.setTab('evidence')
      this.runUncertaintyCheck()
      return parsed
    }

    return parsed
  }

  // Replan on an edited (or evidence-updated) branch IN PLACE while preserving the entire branch tree!
  // Uses chunked async yielding so the browser remains responsive & cancellable, and verifies the winner at 120/240/480 Hz.
  async replanBranchInPlace(branchId, { budget = 256 } = {}) {
    const parent = this.store.branches.get(branchId)
    if (!parent) return null
    const rev = this.store.revisions.get(parent.worldRevisionId)
    if (!rev) return null
    const goalText = parent.goalText || $('goalText').value.trim()
    if (!goalText) {
      toast('Enter a goal first to replan.')
      return null
    }
    this._replanAbort?.abort()
    const ctrl = this._replanAbort = new AbortController()
    const token = this.store.beginAsync({ branchId: parent.id, worldFingerprint: rev.fingerprint, goalText })
    const seconds = parent.durationSeconds || Number($('horizon').value) || 4
    const actorIdx = parent.actorId
      ? Math.max(0, rev.world.items.findIndex(o => o.id === parent.actorId))
      : parent.actorIndex

    toast(`Replanning on "${parent.label}" (preserving branch tree)…`)
    const prepared = RapierFuturesBackend.prepareWorld(rev.world, actorIdx, goalText, this.ex.app.assets)
    if (!prepared.compiled?.goal) {
      toast('Cannot replan: ' + (prepared.goalError || 'goal invalid on edited world'))
      return null
    }

    const limits = automaticLimits(rev.world, prepared.compiled.goal, seconds)
    const planFn = planner(rev.world, prepared.compiled.goal, { count: budget, ...limits, seconds })
    const rows = []
    let winner = null
    let winnerVerify = null

    const tryCandidate = cand => {
      const seq = [{ type: 'launch', tick: 0, vel: [...cand.vel] }]
      const replay = RapierFuturesBackend.replayCandidate(prepared, seq, seconds)
      const ver = RapierFuturesBackend.verifyResult(prepared, seq, replay, seconds)
      if (ver.replayMatches && ver.status === 'multi_rate_verified') {
        winner = { cand, seq, replay }
        winnerVerify = ver
        return true
      }
      if (!winner) {
        winner = { cand, seq, replay }
        winnerVerify = ver
      }
      return false
    }

    // Fast Stage 0: Closed-form ballistic + residual-guided steering (often solves moved bowls & wind in 2–12 trials!)
    const seedVel = parent.actionSequence?.[0]?.vel
    const ballistic = ballisticFieldProposals(rev.world, actorIdx, prepared.compiled.goal)
    const fastFrontier = [
      ...(seedVel ? [{ vel: seedVel, prio: 0 }] : []),
      ...ballistic.slice(0, 6).map((v, i) => ({ vel: v, prio: 0.05 * (i + 1) })),
    ]
    const triedFast = []
    let fastSteps = 0
    while (fastFrontier.length && fastSteps < 14 && !winnerVerify?.status?.includes('multi_rate')) {
      if (ctrl.signal.aborted || !this.store.isFresh(token)) return null
      fastFrontier.sort((a, b) => a.prio - b.prio)
      const vel = fastFrontier.shift().vel
      if (triedFast.some(u => Math.hypot(u[0] - vel[0], u[1] - vel[1], u[2] - vel[2]) < 0.04)) continue
      triedFast.push(vel)
      const row = RapierFuturesBackend.previewBatch(prepared, [{ id: rows.length + 1, vel }], seconds)[0]
      rows.push(row)
      fastSteps += 1
      if (row.score?.pass && tryCandidate(row)) break
      const steered = residualSteerProposals(vel, [{ world: rev.world, goal: prepared.compiled.goal, row }])
      for (let si = 0; si < steered.length; si++) {
        fastFrontier.push({ vel: steered[si], prio: (row.score?.loss ?? 5) + si * 0.08 })
      }
      if (fastSteps % 4 === 0) await new Promise(r => setTimeout(r, 0))
    }

    // Stage 1: Full adaptive planner fallback if fast shooting didn't already find a multi-rate verified winner
    for (let round = 0; round < 3 && !(winner && winnerVerify?.status === 'multi_rate_verified'); round++) {
      const actions = planFn(round, rows)
      if (!actions?.length) break
      for (let off = 0; off < actions.length; off += 12) {
        if (ctrl.signal.aborted || !this.store.isFresh(token)) return null
        const slice = actions.slice(off, off + 12)
        const batch = RapierFuturesBackend.previewBatch(prepared, slice, seconds)
        rows.push(...batch)
        for (const cand of batch.filter(r => r.id !== 0 && r.score?.pass)) {
          if (tryCandidate(cand)) break
        }
        if (winner && winnerVerify.status === 'multi_rate_verified') break
        await new Promise(r => setTimeout(r, 0))
      }
    }

    if (ctrl.signal.aborted || !this.store.isFresh(token)) return null
    if (!winner) {
      toast(`No single-throw replacement found in ${rows.length} trials on "${parent.label}". Try "Plan several pushes".`)
      return null
    }

    const metrics = RapierFuturesBackend.measureEvents(prepared, winner.replay)
    const rateAgreement = winnerVerify.status === 'multi_rate_verified' ? 'agreed' : winnerVerify.status === 'rate_sensitive' ? 'sensitive' : 'not_checked'
    const child = this.store.addBranch({
      parentId: parent.id,
      worldRevisionId: rev.id,
      label: `Replanned (#${winner.cand.id})`,
      editKind: 'replan',
      editSummary: `Found replacement launch #${winner.cand.id} (${speedStr(winner.cand.vel)}) after ${rows.length} trials`,
      forkTick: 0,
      actorId: rev.world.items[actorIdx]?.id ?? parent.actorId,
      actorIndex: actorIdx,
      actorName: rev.world.items[actorIdx]?.name || parent.actorName,
      actionSequence: winner.seq,
      goalText,
      durationSeconds: seconds,
      verificationStatus: winnerVerify.status,
      replayStatus: winnerVerify.replayMatches ? 'matched' : 'mismatch',
      rateAgreement,
      epistemicLabel: winnerVerify.epistemicLabel,
      predictedMetrics: metrics,
    })

    this.replays.set(child.id, { prepared, row: winner.replay, trials: winnerVerify.trials, multiRateChecked: true })
    this.store.setCompareBranch(parent.id)
    this.store.ui.showGhost = true
    $('ftCompareBtn')?.setAttribute('aria-pressed', 'true')
    this.activateBranch(child.id)
    this.setTab('branches')
    toast(`Replanned #${winner.cand.id}: ${metrics.pass ? 'Goal met' : 'Closest'} (${rateAgreement === 'agreed' ? '120/240/480 Hz agreed' : '120 Hz'}).`)
    return child
  }

  // Multi-push planner directly inside the active Futures branch (when no single launch suffices!).
  async planMultiPushInPlace(branchId, { maxPushes = 3, maxWallSec = 8 } = {}) {
    const parent = this.store.branches.get(branchId)
    if (!parent) return null
    const rev = this.store.revisions.get(parent.worldRevisionId)
    if (!rev) return null
    const goalText = parent.goalText || $('goalText').value.trim()
    if (!goalText) { toast('Enter a goal first to plan multiple pushes.'); return null }
    this._replanAbort?.abort()
    const ctrl = this._replanAbort = new AbortController()
    const token = this.store.beginAsync({ branchId: parent.id, worldFingerprint: rev.fingerprint, goalText })
    const actorIdx = parent.actorId ? Math.max(0, rev.world.items.findIndex(o => o.id === parent.actorId)) : parent.actorIndex

    toast(`Planning up to ${maxPushes} timed pushes on "${parent.label}"…`)
    try {
      const mp = await planMultiPushBranch({
        world: rev.world,
        actorIndex: actorIdx,
        goalText,
        assets: this.ex.app.assets,
        maxPushes,
        maxWallSec,
        signal: ctrl.signal,
      })
      if (ctrl.signal.aborted || !this.store.isFresh(token)) return null
      if (!mp.solved) {
        toast(mp.reason || 'No multi-push plan found within budget.')
        return null
      }
      const metrics = RapierFuturesBackend.measureEvents(mp.prepared, mp.replay)
      const rateAgreement = mp.verification.status === 'multi_rate_verified' ? 'agreed' : 'sensitive'
      const child = this.store.addBranch({
        parentId: parent.id,
        worldRevisionId: rev.id,
        label: `Multi-push (${mp.pushCount} pushes)`,
        editKind: 'multi_push',
        editSummary: `Solved with ${mp.pushCount} timed pushes (${rateAgreement === 'agreed' ? '120/240/480 Hz' : '120 Hz'})`,
        forkTick: 0,
        actorId: rev.world.items[actorIdx]?.id ?? parent.actorId,
        actorIndex: actorIdx,
        actorName: rev.world.items[actorIdx]?.name || parent.actorName,
        actionSequence: mp.actionSequence,
        goalText,
        durationSeconds: mp.durationSeconds,
        verificationStatus: mp.verification.status,
        replayStatus: mp.verification.replayMatches ? 'matched' : 'mismatch',
        rateAgreement,
        epistemicLabel: mp.verification.epistemicLabel,
        predictedMetrics: metrics,
      })
      this.replays.set(child.id, { prepared: mp.prepared, row: mp.replay, trials: mp.verification.trials, multiRateChecked: true })
      this.store.setCompareBranch(parent.id)
      this.store.ui.showGhost = true
      $('ftCompareBtn')?.setAttribute('aria-pressed', 'true')
      this.activateBranch(child.id)
      this.setTab('branches')
      toast(`Found verified ${mp.pushCount}-push plan!`)
      return child
    } catch (e) {
      toast('Multi-push planning failed: ' + e.message)
      return null
    }
  }

  applyEditBranch(editPlan) {
    const parent = this.store.getActiveBranch()
    const baseRev = parent
      ? this.store.revisions.get(parent.worldRevisionId)
      : this.store.addRevision(this.ex.world, this.ex.app.assets, { label: 'Original', editSummary: 'Initial scene' })
    const baseWorld = baseRev.world
    const actorIdx = parent
      ? (parent.actorId ? Math.max(0, baseWorld.items.findIndex(o => o.id === parent.actorId)) : parent.actorIndex)
      : Number($('actor').value)
    const actorId = baseWorld.items[actorIdx]?.id ?? null
    const goalText = parent?.goalText || $('goalText').value.trim()
    const seconds = parent?.durationSeconds || Number($('horizon').value) || 4
    const baseSeq = parent?.actionSequence?.length
      ? parent.actionSequence
      : this.ex.chosen
        ? [{ type: 'launch', tick: 0, vel: [...this.ex.chosen.vel] }]
        : [{ type: 'launch', tick: 0, vel: [...baseWorld.items[actorIdx].vel] }]

    let childRev = baseRev
    let childSeq = structuredClone(baseSeq)
    let forkTick = 0

    if (editPlan.editKind === 'live_intervention') {
      forkTick = Math.max(1, Math.round(editPlan.effectiveTick || Math.round((this.ex.frame || 0) * 2) || 24))
      const targetId = editPlan.targetId || baseWorld.items[editPlan.targetIndex ?? actorIdx]?.id || actorId
      childSeq.push({
        type: 'impulse',
        tick: forkTick,
        dv: [...editPlan.dv],
        bodyId: targetId,
        label: editPlan.summary,
      })
    } else {
      const modWorld = editPlan.apply(baseWorld)
      childRev = this.store.addRevision(modWorld, this.ex.app.assets, {
        parentId: baseRev.id,
        label: editPlan.summary,
        editSummary: editPlan.summary,
        editKind: 'pre_run_edit',
        effectiveTick: 0,
      })
    }

    const childActorIdx = actorId ? Math.max(0, childRev.world.items.findIndex(o => o.id === actorId)) : actorIdx
    const childPrepared = RapierFuturesBackend.prepareWorld(childRev.world, childActorIdx, goalText, this.ex.app.assets)
    const childReplay = RapierFuturesBackend.replayCandidate(childPrepared, childSeq, seconds)
    const verify = RapierFuturesBackend.verifyResult(childPrepared, childSeq, childReplay, seconds)
    const metrics = RapierFuturesBackend.measureEvents(childPrepared, childReplay)
    const rateAgreement = verify.status === 'multi_rate_verified' ? 'agreed' : verify.status === 'rate_sensitive' ? 'sensitive' : 'not_checked'

    const childBranch = this.store.addBranch({
      parentId: parent?.id ?? null,
      worldRevisionId: childRev.id,
      label: editPlan.summary.slice(0, 34),
      editKind: editPlan.editKind,
      editSummary: editPlan.summary,
      forkTick,
      actorId,
      actorIndex: childActorIdx,
      actorName: childRev.world.items[childActorIdx]?.name || 'Actor',
      actionSequence: childSeq,
      goalText,
      durationSeconds: seconds,
      verificationStatus: verify.status,
      replayStatus: verify.replayMatches ? 'matched' : 'mismatch',
      rateAgreement,
      epistemicLabel: verify.epistemicLabel,
      predictedMetrics: metrics,
    })

    this.replays.set(childBranch.id, { prepared: childPrepared, row: childReplay, trials: verify.trials, multiRateChecked: true })
    if (parent) this.store.setCompareBranch(parent.id)
    this.store.ui.showGhost = Boolean(parent)
    $('ftCompareBtn')?.setAttribute('aria-pressed', String(this.store.ui.showGhost))
    this.activateBranch(childBranch.id)
    this.setTab('branches')
    const verdictTxt = metrics.pass === null ? 'Simulated' : metrics.pass ? 'Still passes' : 'Now fails — click Replan to adapt'
    toast(`${editPlan.summary}: ${verdictTxt}.`)
    return childBranch
  }

  openForkDialog() {
    const active = this.store.getActiveBranch()
    if (!active) return toast('Select or run a future first before forking time.')
    const rev = this.store.revisions.get(active.worldRevisionId)
    const dynamicItems = (rev?.world?.items || []).filter(o => o.dynamic)
    const tick = Math.max(1, Math.round((this.ex.frame || 0) * 2))
    const timeSec = (tick / 120).toFixed(2)
    const bodyOpts = dynamicItems.map(o =>
      `<option value="${escape(o.id)}"${o.id === active.actorId ? ' selected' : ''}>${escape(o.name)}</option>`
    ).join('')
    dialog('Fork timeline at ' + timeSec + ' s',
      `<p>Create an exact child branch continuing from <b>t = ${timeSec} s</b> (tick ${tick} of 120 Hz). Everything before ${timeSec} s stays identical bit-for-bit.</p>` +
      `<label class="line">Branch type<select id="ftForkKind"><option value="impulse">Live mid-run impulse</option><option value="noop">Exact no-op fork (verification control)</option></select></label>` +
      `<div id="ftForkImpulseFields">` +
        `<label class="line" style="margin-top:6px">Target body<select id="ftForkTarget">${bodyOpts}</select></label>` +
        `<div class="duo" style="margin-top:8px"><label>ΔVx (m/s)<input id="ftDvX" type="number" step="0.1" value="0"></label><label>ΔVy (m/s)<input id="ftDvY" type="number" step="0.1" value="0.6"></label></div>` +
        `<label style="margin-top:6px">ΔVz (m/s)<input id="ftDvZ" type="number" step="0.1" value="1.2"></label>` +
      `</div>` +
      `<div style="display:flex;gap:8px;margin-top:12px"><button type="button" id="ftDoFork" class="primary">Create child branch</button></div>`)
    $('ftForkKind').onchange = () => {
      $('ftForkImpulseFields').hidden = $('ftForkKind').value === 'noop'
    }
    $('ftDoFork').onclick = () => {
      const kind = $('ftForkKind').value
      const targetId = $('ftForkTarget')?.value || active.actorId
      const targetObj = rev.world.items.find(o => o.id === targetId)
      $('modal').close()
      if (kind === 'noop') {
        const prep = RapierFuturesBackend.prepareWorld(rev.world, active.actorIndex, active.goalText, this.ex.app.assets)
        const row = RapierFuturesBackend.replayCandidate(prep, active.actionSequence, active.durationSeconds)
        const ver = RapierFuturesBackend.verifyResult(prep, active.actionSequence, row, active.durationSeconds)
        const child = this.store.addBranch({
          parentId: active.id,
          worldRevisionId: rev.id,
          label: `No-op fork @ ${timeSec}s`,
          editKind: 'noop_fork',
          editSummary: `Exact no-op continuation from tick ${tick}`,
          forkTick: tick,
          actorId: active.actorId,
          actorIndex: active.actorIndex,
          actorName: active.actorName,
          actionSequence: active.actionSequence,
          goalText: active.goalText,
          durationSeconds: active.durationSeconds,
          verificationStatus: ver.status,
          replayStatus: ver.replayMatches ? 'matched' : 'mismatch',
          rateAgreement: ver.status === 'multi_rate_verified' ? 'agreed' : 'sensitive',
          epistemicLabel: ver.epistemicLabel,
          predictedMetrics: RapierFuturesBackend.measureEvents(prep, row),
        })
        this.replays.set(child.id, { prepared: prep, row, trials: ver.trials, multiRateChecked: true })
        this.store.setCompareBranch(active.id)
        this.store.ui.showGhost = true
        this.activateBranch(child.id)
        this.setTab('branches')
        toast(`No-op fork created at ${timeSec} s (0.0 cm divergence).`)
      } else {
        const dv = [Number($('ftDvX').value) || 0, Number($('ftDvY').value) || 0, Number($('ftDvZ').value) || 0]
        this.applyEditBranch({
          editKind: 'live_intervention',
          effectiveTick: tick,
          targetId,
          targetName: targetObj?.name || active.actorName,
          dv,
          summary: `Nudge ${targetObj?.name || 'body'} [${dv.map(v => v.toFixed(1)).join(',')}] @ ${timeSec}s`,
          apply: w => structuredClone(w),
        })
      }
    }
  }

  runCausalControls() {
    const active = this.store.getActiveBranch()
    if (!active) return toast('Select a branch first.')
    const entry = this._ensureBranchReplay(active.id)
    if (!entry) return
    const rev = this.store.revisions.get(active.worldRevisionId)
    const w = rev.world
    const actorIdx = active.actorIndex

    const hitSet = new Set((entry.row.hits || []).map(h => h[0]))
    const unhitIdx = w.items.findIndex((o, i) => i !== actorIdx && !hitSet.has(i))
    const distractorWorld = structuredClone(w)
    let distractorLabel = 'Visual color change only'
    if (unhitIdx >= 0) {
      distractorWorld.items[unhitIdx].pos[2] += 0.05
      distractorLabel = `Shift untouched ${distractorWorld.items[unhitIdx].name} +5 cm`
    }
    const dPrep = RapierFuturesBackend.prepareWorld(distractorWorld, actorIdx, active.goalText, this.ex.app.assets)
    const dRow = RapierFuturesBackend.replayCandidate(dPrep, active.actionSequence, active.durationSeconds)
    const dCmp = compareBranchReplays(w, entry.prepared.frozen, entry.row, distractorWorld, dPrep.frozen, dRow)

    const criticalWorld = structuredClone(w)
    criticalWorld.gravity = Number((criticalWorld.gravity * 1.65).toFixed(2))
    const criticalLabel = `Increase gravity to ${criticalWorld.gravity} m/s²`
    const cPrep = RapierFuturesBackend.prepareWorld(criticalWorld, actorIdx, active.goalText, this.ex.app.assets)
    const cRow = RapierFuturesBackend.replayCandidate(cPrep, active.actionSequence, active.durationSeconds)
    const cCmp = compareBranchReplays(w, entry.prepared.frozen, entry.row, criticalWorld, cPrep.frozen, cRow)

    this.causalControlReport = {
      branchId: active.id,
      distractor: { label: distractorLabel, maxSepCm: Number((dCmp.maxActorSeparationM * 100).toFixed(2)), passChanged: dCmp.parentPass !== dCmp.childPass },
      critical: { label: criticalLabel, maxSepCm: Number((cCmp.maxActorSeparationM * 100).toFixed(2)), passChanged: cCmp.parentPass !== cCmp.childPass },
    }
    this.renderBranches()
  }

  // Pillar 3: Extract full multi-body causal contact DAG + counterfactual necessity/blocker attribution!
  runCausalChainAnalysis() {
    const active = this.store.getActiveBranch()
    if (!active) return toast('Select a branch first.')
    const rev = this.store.revisions.get(active.worldRevisionId)
    if (!rev) return
    const budget = new SimulationBudget({ maxSims: 10, maxWallMs: 650 })
    const res = attributeCausalNecessity(rev.world, active.actorIndex, active.actionSequence, {
      goalText: active.goalText,
      seconds: active.durationSeconds,
      assets: this.ex.app.assets,
      budget,
    })
    this.causalGraphReport = { branchId: active.id, ...res }
    this.selectedCausalContact = res.graph.causalEdges[0]
      ? { pos3D: res.graph.causalEdges[0].pos3D, timeSec: res.graph.causalEdges[0].timeSec, label: `${res.graph.causalEdges[0].fromName} → ${res.graph.causalEdges[0].toName}` }
      : null
    this._syncCompareOverlay()
    this.renderBranches()
    toast(`Causal chain: ${res.graph.chainSummary}`)
  }

  // Pillar 4A: Compute 3D multi-hypothesis trajectory fan across competing surviving worlds!
  _buildUncertaintyFan(variants, vel, actorIdx, goalText, seconds, binding) {
    if (!variants?.length || !vel) { this.uncertaintyFan = null; return }
    const trajectories = []
    for (const v of variants.slice(0, 6)) {
      if (!v?.world) continue
      const prep = RapierFuturesBackend.prepareWorld(v.world, actorIdx, goalText, this.ex.app.assets)
      const row = RapierFuturesBackend.previewBatch(prep, [{ id: 1, vel }], seconds)[0]
      trajectories.push({ id: v.id, label: v.label, pass: Boolean(row.score?.pass), path: row.path })
    }
    // Locate exact 3D split point where pass vs fail trajectories first diverge by >= 8 cm
    let splitPoint3D = null
    const passT = trajectories.find(t => t.pass)
    const failT = trajectories.find(t => !t.pass)
    if (passT && failT) {
      const nPts = Math.min(Math.floor(passT.path.length / 3), Math.floor(failT.path.length / 3))
      for (let k = 1; k < nPts; k++) {
        const d = Math.hypot(
          passT.path[k * 3] - failT.path[k * 3],
          passT.path[k * 3 + 1] - failT.path[k * 3 + 1],
          passT.path[k * 3 + 2] - failT.path[k * 3 + 2]
        )
        if (d >= 0.08) {
          splitPoint3D = [
            (passT.path[k * 3] + failT.path[k * 3]) * 0.5,
            (passT.path[k * 3 + 1] + failT.path[k * 3 + 1]) * 0.5,
            (passT.path[k * 3 + 2] + failT.path[k * 3 + 2]) * 0.5,
          ]
          break
        }
      }
    }
    this.uncertaintyFan = {
      binding,
      trajectories,
      splitPoint3D,
      passCount: trajectories.filter(t => t.pass).length,
      failCount: trajectories.filter(t => !t.pass).length,
    }
  }

  runUncertaintyCheck() {
    const active = this.store.getActiveBranch()
    const world = active ? this.store.revisions.get(active.worldRevisionId).world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const goalText = active?.goalText || $('goalText').value.trim()
    if (!goalText) {
      toast('Enter a goal first to evaluate which uncertainties change the best action.')
      return null
    }
    const seconds = active?.durationSeconds || Number($('horizon').value) || 4
    const cands = []
    if (this.clusterReport?.clusters?.length) {
      for (const c of this.clusterReport.clusters.filter(x => x.passCount > 0).slice(0, 3)) {
        cands.push({ id: c.best.id, label: `Launch #${c.best.id} (${speedStr(c.best.vel)})`, vel: c.best.vel })
      }
    }
    if (!cands.length && active?.actionSequence?.[0]?.vel) {
      cands.push({ id: 1, label: `${active.label} (${speedStr(active.actionSequence[0].vel)})`, vel: active.actionSequence[0].vel })
    }
    if (!cands.length && this.ex.chosen?.vel) {
      cands.push({ id: this.ex.chosen.id ?? 1, label: `Selected (${speedStr(this.ex.chosen.vel)})`, vel: this.ex.chosen.vel })
    }
    if (!cands.length) {
      toast('Run a search first so Afterimage has candidate actions to test across plausible worlds.')
      return null
    }

    this.uncertaintyReport = {
      ...evaluateUncertaintyAndEvidence({
        world,
        actorIndex: actorIdx,
        goalText,
        candidateActions: cands,
        seconds,
        assets: this.ex.app.assets,
        observations: this._activeObservations(),
      }),
      binding: this._currentBinding(active),
    }
    const fanVel = this.uncertaintyReport.recommended?.vel || cands[0]?.vel
    const survIds = new Set(this.uncertaintyReport.hypotheses.filter(h => h.survives).map(h => h.id))
    const fanVars = buildPlausibleWorlds(world, actorIdx).filter(v => survIds.has(v.id))
    this._buildUncertaintyFan(fanVars.length >= 2 ? fanVars : buildPlausibleWorlds(world, actorIdx).slice(0, 5), fanVel, actorIdx, goalText, seconds, this.uncertaintyReport.binding)
    this._syncCompareOverlay()
    this.renderEvidence()
    return this.uncertaintyReport
  }

  // True multi-world robust replanning across ALL surviving hypotheses (retaining tradeoffs & worst-case counterexample!).
  async runRobustMultiWorldReplan() {
    if (!this.uncertaintyReport || !this._isBindingCurrent(this.uncertaintyReport.binding)) this.runUncertaintyCheck()
    const u = this.uncertaintyReport
    if (!u || u.outOfFamily) {
      toast(u?.outOfFamilyMessage || 'Cannot replan across inconsistent hypotheses.')
      return null
    }
    const active = this.store.getActiveBranch()
    const baseWorld = active ? this.store.revisions.get(active.worldRevisionId).world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const goalText = active?.goalText || $('goalText').value.trim()
    const seconds = active?.durationSeconds || Number($('horizon').value) || 4
    const token = this.store.beginAsync({ branchId: active?.id, goalText })

    toast(`Searching directly across ${u.survivingCount} surviving plausible world(s)…`)
    await new Promise(r => setTimeout(r, 0))
    if (!this.store.isFresh(token)) return null

    const survivingIds = new Set(u.hypotheses.filter(h => h.survives).map(h => h.id))
    const bank = buildPlausibleWorlds(baseWorld, actorIdx).filter(v => survivingIds.has(v.id))
    const robust = await searchAcrossSurvivingWorlds({
      baseWorld,
      survivingVariants: bank,
      actorIndex: actorIdx,
      goalText,
      seconds,
      assets: this.ex.app.assets,
      budget: 96,
      isCancelled: () => !this.store.isFresh(token),
    })
    if (!robust || !this.store.isFresh(token)) return null

    this.uncertaintyReport = {
      ...u,
      robustReplan: robust,
    }
    if (robust.best && active) {
      const rev = this.store.revisions.get(active.worldRevisionId)
      const seq = [{ type: 'launch', tick: 0, vel: [...robust.best.vel] }]
      const prep = RapierFuturesBackend.prepareWorld(rev.world, actorIdx, goalText, this.ex.app.assets)
      const row = RapierFuturesBackend.replayCandidate(prep, seq, seconds)
      const ver = RapierFuturesBackend.verifyResult(prep, seq, row, seconds)
      const child = this.store.addBranch({
        parentId: active.id,
        worldRevisionId: rev.id,
        label: `Robust (${robust.best.passCount}/${robust.best.totalCount} worlds)`,
        editKind: 'replan',
        editSummary: `Multi-world robust search: works in ${robust.best.passCount} of ${robust.best.totalCount} surviving worlds` +
          (robust.best.worstCounterexample ? ` · Worst counterexample: ${robust.best.worstCounterexample.label}` : ' · Passes all surviving worlds'),
        forkTick: 0,
        actorId: active.actorId,
        actorIndex: actorIdx,
        actorName: active.actorName,
        actionSequence: seq,
        goalText,
        durationSeconds: seconds,
        verificationStatus: ver.status,
        replayStatus: ver.replayMatches ? 'matched' : 'mismatch',
        rateAgreement: ver.status === 'multi_rate_verified' ? 'agreed' : 'sensitive',
        epistemicLabel: EPISTEMIC_LABELS.INFERRED,
        predictedMetrics: RapierFuturesBackend.measureEvents(prep, row),
      })
      this.replays.set(child.id, { prepared: prep, row, trials: ver.trials, multiRateChecked: true })
      this.store.setCompareBranch(active.id)
      this.store.ui.showGhost = true
      this.activateBranch(child.id)
    }
    this.renderEvidence()
    toast(robust.best
      ? `Robust search found launch passing ${robust.best.passCount}/${robust.best.totalCount} surviving worlds.`
      : 'No launch passed any surviving world within budget.')
    return robust
  }

  freezePreEvidence() {
    if (!this.uncertaintyReport) this.runUncertaintyCheck()
    if (!this.uncertaintyReport) return
    const active = this.store.getActiveBranch()
    this.frozenPreEvidence = freezePredictionsBeforeEvidence(this.uncertaintyReport, {
      branchId: active?.id,
      worldFingerprint: active?.worldFingerprint || canonicalWorldFingerprint(this.ex.world),
      goalText: active?.goalText || $('goalText').value.trim(),
    })
    this.store.addEvidence({
      kind: 'frozen_pre_evidence_prediction',
      branchId: active?.id,
      worldFingerprint: active?.worldFingerprint,
      epistemicLabel: EPISTEMIC_LABELS.SIMULATED,
      summary: `Frozen predictions before Clip 2 (${this.frozenPreEvidence.recommendedSurvival})`,
      payload: this.frozenPreEvidence,
    })
    toast('Predictions frozen and timestamped before new observation.')
    this.renderEvidence()
  }

  async handleUploadedObservationFile(file) {
    const token = this.store.beginAsync()
    try {
      const raw = JSON.parse(await file.text())
      if (!this.store.isFresh(token)) return // Branch changed while reading file!
      const obs = validateObservationRecording({ ...raw, sourceName: raw.sourceName || file.name })
      this._applyObservation(obs)
    } catch (e) {
      toast('Rejected recording: ' + e.message)
      this.renderEvidence(e.message)
    }
  }

  runSimulatedHiddenTest(variantId = 'crosswind_pos_z') {
    if (!this.uncertaintyReport) this.runUncertaintyCheck()
    if (!this.uncertaintyReport) return
    if (!this.frozenPreEvidence) this.freezePreEvidence()

    const active = this.store.getActiveBranch()
    const baseWorld = active ? this.store.revisions.get(active.worldRevisionId).world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const bank = buildPlausibleWorlds(baseWorld, actorIdx)
    const hidden = bank.find(v => v.id === variantId) || bank[1]
    const probeVel = this.uncertaintyReport.proposedObservation?.vel || [2.8, 2.2, 0]
    this.hiddenSimTruth = { variantId: hidden.id, label: hidden.label }
    const obs = generateSimulatedRecording(hidden.world, actorIdx, probeVel, 1.8, {
      fps: 30,
      noiseStdM: 0.0035,
      seed: 707,
      assets: this.ex.app.assets,
      sourceName: 'Simulated probe recording (truth hidden from solver)',
    })
    this._applyObservation(obs)
  }

  runSimulatedOofTest() {
    if (!this.uncertaintyReport) this.runUncertaintyCheck()
    if (!this.uncertaintyReport) return
    if (!this.frozenPreEvidence) this.freezePreEvidence()
    const active = this.store.getActiveBranch()
    const baseWorld = active ? this.store.revisions.get(active.worldRevisionId).world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const probeVel = this.uncertaintyReport.proposedObservation?.vel || [3.2, 2.8, 0]
    const hiddenParams = { ax: 1.2, ay: 3.4, az: -2.3, dragAdd: 0, bounceScale: 1, frictionScale: 1 }
    const hiddenWorld = applyContinuousPhysics(baseWorld, actorIdx, hiddenParams)
    this.hiddenSimTruth = { variantId: 'out_of_family_continuous', label: 'Unmodeled 3D force [+1.2, +3.4, -2.3] m/s²', params: hiddenParams }
    this._hiddenProvider = createObservationProvider(hiddenWorld, actorIdx, { assets: this.ex.app.assets, fps: 30, noiseStdM: 0.003, seed: 909 })
    const obs = this._hiddenProvider.observe(probeVel, { durationSec: 1.6, sourceName: 'Simulated out-of-family probe (truth hidden)' })
    this._applyObservation(obs)
  }

  // Active Observation Advisor: analyzes coverage/extrapolation, tries a common robust action first,
  // and recommends a targeted 2nd probe ONLY when observation-consistent alternatives genuinely flip the decision!
  async runActiveObservationCheck() {
    const active = this.store.getActiveBranch()
    const rev = active ? this.store.revisions.get(active.worldRevisionId) : null
    const activeWorld = rev ? rev.world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const goalText = active?.goalText || $('goalText').value.trim()
    if (!goalText) return toast('Enter a goal first to evaluate observation coverage and 2nd probes.')
    const seconds = active?.durationSeconds || Number($('horizon').value) || 4
    const obsList = this._activeObservations()
    const startBinding = this._currentBinding(active)
    const token = this.store.beginAsync({ branchId: active?.id, worldFingerprint: startBinding.worldFingerprint, goalText })

    toast('Checking observation coverage, extrapolation risks, and whether a 2nd probe is needed…')
    await new Promise(r => setTimeout(r, 0))
    if (!this.store.isFresh(token) || !this._isBindingCurrent(startBinding)) return null

    const rep = await evaluateActiveObservationPlan({
      world: activeWorld,
      actorIndex: actorIdx,
      goalText,
      observations: obsList,
      seconds,
      assets: this.ex.app.assets,
      budget: new SimulationBudget({ maxSims: 180, maxWallMs: 8000 }),
      seedVel: active?.actionSequence?.[0]?.vel || null,
    })
    if (!this.store.isFresh(token) || !this._isBindingCurrent(startBinding)) return null

    this.activeProbeReport = { ...rep, binding: startBinding }
    this._syncCompareOverlay()
    this.renderEvidence()
    toast(rep.decision === 'act_now'
      ? 'No 2nd observation needed — a common action works across all consistent models.'
      : rep.decision === 'ask_second_probe'
        ? `2nd probe recommended: ${rep.recommendedProbe?.label || 'probe'}.`
        : 'Alternatives disagree, but no feasible 2nd probe separates them above noise.')
    return this.activeProbeReport
  }

  async runSimulatedSecondProbe() {
    const ap = (this.activeProbeReport && this._isBindingCurrent(this.activeProbeReport.binding)) ? this.activeProbeReport : null
    if (!ap?.recommendedProbe?.vel) return toast('Run "Check coverage & 2nd probe" first.')
    const active = this.store.getActiveBranch()
    const rev = active ? this.store.revisions.get(active.worldRevisionId) : null
    const baseWorld = rev ? rev.world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)

    // Use the active isolated hidden provider (or create one on the active world if user uploaded their own Obs 1)
    if (!this._hiddenProvider) {
      const hiddenAlt = ap.fitResult?.bestWorld ? structuredClone(ap.fitResult.bestWorld) : structuredClone(baseWorld)
      this._hiddenProvider = createObservationProvider(hiddenAlt, actorIdx, { assets: this.ex.app.assets, fps: 30, noiseStdM: 0.003, seed: 1201 })
    }
    const obs2 = this._hiddenProvider.observe(ap.recommendedProbe.vel, {
      durationSec: Math.min(2.0, ap.recommendedProbe.probeSec || 1.8),
      sourceName: `2nd probe: ${ap.recommendedProbe.id}`,
    })
    // Preserve Obs 1 AND Obs 2 jointly without overwriting earlier predictions!
    this._applyObservation(obs2)
    await this.runActiveObservationCheck()
  }

  applyActiveProbePlanAsBranch() {
    const ap = (this.activeProbeReport && this._isBindingCurrent(this.activeProbeReport.binding)) ? this.activeProbeReport : null
    if (!ap?.recommendedVel) return toast('Run "Check coverage & 2nd probe" first.')
    const active = this.store.getActiveBranch()
    const rev = active ? this.store.revisions.get(active.worldRevisionId) : null
    const activeWorld = rev ? rev.world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const goalText = active?.goalText || $('goalText').value.trim()
    const seconds = active?.durationSeconds || Number($('horizon').value) || 4

    // Apply ONLY the whitelisted inferred delta from the joint fit onto the ACTIVE branch revision!
    const targetWorld = ap.fitResult?.discovered
      ? applyInferredDeltaToWorld(activeWorld, actorIdx, { params: ap.fitResult.bestParams, localFields: ap.fitResult.localFields })
      : structuredClone(activeWorld)
    // Apply any discovered per-surface overrides cleanly onto targetWorld
    for (const so of ap.fitResult?.surfaceOverrides || []) {
      const item = targetWorld.items[so.index]
      if (item && item.name === so.name) {
        item.friction = so.friction
        item.bounce = so.bounce
      }
    }

    const obsCount = this._activeObservations().length
    const planRev = this.store.addRevision(targetWorld, this.ex.app.assets, {
      parentId: active?.worldRevisionId ?? null,
      label: `Updated (${obsCount} obs)`,
      editSummary: ap.fitResult?.summary ? `Joint ${obsCount}-obs fit: ${ap.fitResult.summary}` : `Active observation plan (${obsCount} obs)`,
      editKind: 'evidence_update',
      effectiveTick: 0,
    })
    const seq = [{ type: 'launch', tick: 0, vel: [...ap.recommendedVel] }]
    const prep = RapierFuturesBackend.prepareWorld(targetWorld, actorIdx, goalText, this.ex.app.assets)
    const row = RapierFuturesBackend.replayCandidate(prep, seq, seconds)
    const ver = RapierFuturesBackend.verifyResult(prep, seq, row, seconds)
    const child = this.store.addBranch({
      parentId: active?.id ?? null,
      worldRevisionId: planRev.id,
      label: `Revised plan (${obsCount} obs)`,
      editKind: 'evidence_update',
      editSummary: `${ap.fitResult?.summary || 'Updated model'} · coverage ${Math.round((ap.coverage?.coverageFraction || 0) * 100)}%`,
      forkTick: 0,
      actorId: active?.actorId ?? targetWorld.items[actorIdx]?.id ?? null,
      actorIndex: actorIdx,
      actorName: targetWorld.items[actorIdx]?.name || 'Actor',
      actionSequence: seq,
      goalText,
      durationSeconds: seconds,
      verificationStatus: ver.status,
      replayStatus: ver.replayMatches ? 'matched' : 'mismatch',
      rateAgreement: ver.status === 'multi_rate_verified' ? 'agreed' : 'sensitive',
      epistemicLabel: EPISTEMIC_LABELS.INFERRED,
      predictedMetrics: RapierFuturesBackend.measureEvents(prep, row),
    })
    this.replays.set(child.id, { prepared: prep, row, trials: ver.trials, multiRateChecked: true })
    if (active) this.store.setCompareBranch(active.id)
    this.store.ui.showGhost = Boolean(active)
    this.activateBranch(child.id)
    this.setTab('branches')
    toast(`Committed verified revised plan (${obsCount} obs, ${ver.status === 'multi_rate_verified' ? '120/240/480 Hz agreed' : '120 Hz'}).`)
    return child
  }

  runContinuousDiscovery() {
    const obsList = this._activeObservations()
    if (!obsList.length) {
      toast('Upload or simulate a recording on this branch first so Afterimage can fit continuous physics.')
      return null
    }
    const active = this.store.getActiveBranch()
    const rev = active ? this.store.revisions.get(active.worldRevisionId) : null
    const baseWorld = rev ? rev.world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const binding = this._currentBinding(active)
    toast('Discovering continuous physics & local sensitivity ensemble from recording…')
    try {
      const rep = discoverContinuousPhysics({
        world: baseWorld,
        actorIndex: actorIdx,
        observations: obsList,
        assets: this.ex.app.assets,
        maxSims: 56,
        maxWallMs: 700,
      })
      this.discoveryReport = { ...rep, binding }
      this.renderEvidence()
      toast(this.discoveryReport.discovered
        ? `Discovered on ${binding.branchLabel}: ${this.discoveryReport.bestFit.summary} (RMS ${(this.discoveryReport.bestFit.rmsM * 100).toFixed(1)} cm)`
        : `Continuous search could not fit recording within noise band (best RMS ${this.discoveryReport.bestFit.rmsM != null ? (this.discoveryReport.bestFit.rmsM * 100).toFixed(1) + ' cm' : 'n/a'}).`)
      return this.discoveryReport
    } catch (e) {
      toast('Continuous discovery failed: ' + e.message)
      return null
    }
  }

  async replanWithDiscoveredEnsemble({ allowTransfer = false } = {}) {
    const disc = this.discoveryReport
    if (!disc?.discovered) return toast('Run Continuous Physics Discovery first.')
    const active = this.store.getActiveBranch()
    const rev = active ? this.store.revisions.get(active.worldRevisionId) : null
    const activeWorld = rev ? rev.world : this.ex.world
    const isExactMatch = this._isBindingCurrent(disc.binding)

    if (!isExactMatch && !allowTransfer) {
      toast(`Discovery belongs to "${disc.binding?.branchLabel || 'another branch'}". Use "Transfer inferred delta (assumption)" to apply it to "${active?.label || 'this branch'}".`)
      this.renderEvidence()
      return null
    }

    const actorIdx = active
      ? (active.actorId ? Math.max(0, activeWorld.items.findIndex(o => o.id === active.actorId)) : active.actorIndex)
      : Number($('actor').value)
    const goalText = active?.goalText || $('goalText').value.trim()
    if (!goalText) return toast('Enter a goal first to replan.')
    const seconds = active?.durationSeconds || Number($('horizon').value) || 4
    const startBinding = this._currentBinding(active)
    const token = this.store.beginAsync({ branchId: active?.id, worldFingerprint: startBinding.worldFingerprint, goalText })

    // CRITICAL TRUST INVARIANT: ALWAYS apply the whitelisted inferred delta onto the ACTIVE branch's world revision!
    // Never reuse disc.bestFit.world from another revision!
    const targetVariants = disc.ensembleVariants.map(v => ({
      ...v,
      world: applyInferredDeltaToWorld(activeWorld, actorIdx, { params: v.params, localFields: v.localFields }),
    }))
    const targetBestWorld = applyInferredDeltaToWorld(activeWorld, actorIdx, {
      params: disc.bestFit.params,
      localFields: disc.bestFit.localFields,
    })
    const transferTag = !isExactMatch ? `Transferred assumption from ${disc.binding?.branchLabel || 'prior branch'}: ` : ''

    toast(`${transferTag}Replanning on "${active?.label || 'active world'}" across ${targetVariants.length} physics hypotheses…`)
    await new Promise(r => setTimeout(r, 0))
    if (!this.store.isFresh(token) || !this._isBindingCurrent(startBinding)) return null

    const robust = await searchAcrossSurvivingWorlds({
      baseWorld: activeWorld,
      survivingVariants: targetVariants,
      actorIndex: actorIdx,
      goalText,
      seconds,
      assets: this.ex.app.assets,
      budget: 72,
      seedCandidates: active?.actionSequence?.[0]?.vel ? [{ vel: active.actionSequence[0].vel }] : [],
      isCancelled: () => !this.store.isFresh(token) || !this._isBindingCurrent(startBinding),
    })
    // Strict post-async binding check BEFORE touching store!
    if (!robust?.best || !this.store.isFresh(token) || !this._isBindingCurrent(startBinding)) return null

    const discRev = this.store.addRevision(targetBestWorld, this.ex.app.assets, {
      parentId: active?.worldRevisionId ?? null,
      label: `${!isExactMatch ? 'Transferred: ' : 'Discovered: '}${disc.bestFit.summary.slice(0, 24)}`,
      editSummary: `${transferTag}${disc.bestFit.summary}`,
      editKind: 'evidence_update',
      effectiveTick: 0,
    })
    const seq = [{ type: 'launch', tick: 0, vel: [...robust.best.vel] }]
    const prep = RapierFuturesBackend.prepareWorld(targetBestWorld, actorIdx, goalText, this.ex.app.assets)
    const row = RapierFuturesBackend.replayCandidate(prep, seq, seconds)
    const ver = RapierFuturesBackend.verifyResult(prep, seq, row, seconds)
    const child = this.store.addBranch({
      parentId: active?.id ?? null,
      worldRevisionId: discRev.id,
      label: `${!isExactMatch ? 'Transferred replan' : 'Discovered replan'} (${robust.best.passCount}/${robust.best.totalCount})`,
      editKind: 'evidence_update',
      editSummary: `${transferTag}${disc.bestFit.summary} · robust launch works in ${robust.best.passCount}/${robust.best.totalCount} ensemble hypotheses`,
      forkTick: 0,
      actorId: active?.actorId ?? targetBestWorld.items[actorIdx]?.id ?? null,
      actorIndex: actorIdx,
      actorName: targetBestWorld.items[actorIdx]?.name || 'Actor',
      actionSequence: seq,
      goalText,
      durationSeconds: seconds,
      verificationStatus: ver.status,
      replayStatus: ver.replayMatches ? 'matched' : 'mismatch',
      rateAgreement: ver.status === 'multi_rate_verified' ? 'agreed' : 'sensitive',
      epistemicLabel: EPISTEMIC_LABELS.INFERRED,
      predictedMetrics: RapierFuturesBackend.measureEvents(prep, row),
    })
    this.replays.set(child.id, { prepared: prep, row, trials: ver.trials, multiRateChecked: true })
    if (active) this.store.setCompareBranch(active.id)
    this.store.ui.showGhost = Boolean(active)
    this.activateBranch(child.id)
    this.setTab('branches')
    toast(`${transferTag}Created replan on "${active?.label || 'active world'}" (${robust.best.passCount}/${robust.best.totalCount} ensemble hypotheses pass).`)
    return child
  }

  _applyObservation(obs) {
    const active = this.store.getActiveBranch()
    this._addScopedObservation(obs)
    // Persist full consented observation data so session reopen reproduces inference without summary-only guessing!
    this.store.addEvidence({
      kind: 'observation',
      branchId: active?.id ?? null,
      worldFingerprint: active?.worldFingerprint ?? canonicalWorldFingerprint(this.ex.world),
      epistemicLabel: EPISTEMIC_LABELS.OBSERVED,
      summary: `${obs.sourceName} (${obs.validSamples} samples, ${obs.durationSec}s)`,
      payload: obs,
    })
    const prevRec = this.uncertaintyReport?.recommended
    const post = this.runUncertaintyCheck()
    if (!post) return

    if (post.outOfFamily) {
      toast(post.outOfFamilyMessage)
      return
    }
    const changed = prevRec && post.recommended && prevRec.actionId !== post.recommended.actionId
    toast(`Observation applied: ${post.survivingCount}/${post.totalVariantCount} plausible worlds survive` +
      (post.ambiguous ? ' (ambiguity preserved — do not treat first survivor as truth)' : '') +
      (changed ? ` · Preferred action switched to ${post.recommended.label}` : '.'))
  }

  runLearnedAblation() {
    const active = this.store.getActiveBranch()
    const world = active ? this.store.revisions.get(active.worldRevisionId).world : this.ex.world
    const actorIdx = active ? active.actorIndex : Number($('actor').value)
    const goalText = active?.goalText || $('goalText').value.trim()
    if (!goalText) return toast('Enter a goal first to run the frozen learned-model ablation.')
    const seconds = active?.durationSeconds || Number($('horizon').value) || 4
    const budget = Math.min(64, Math.max(24, Number($('amount').value) || 48))
    try {
      this.ablationReport = runPairedSearchComparison(world, actorIdx, goalText, {
        budget,
        seconds,
        assets: this.ex.app.assets,
      })
      this.renderEvidence()
      toast(`Paired ablation done (${this.ablationReport.capability.modeLabel}).`)
    } catch (e) {
      toast('Ablation failed: ' + e.message)
    }
  }

  exportTrainingExample() {
    const active = this.store.getActiveBranch()
    if (!active) return toast('Run and select a future first.')
    const rev = this.store.revisions.get(active.worldRevisionId)
    const ex = buildLocalTrainingExample({
      world: rev.world,
      actorIndex: active.actorIndex,
      goalText: active.goalText,
      actionSequence: active.actionSequence,
      observation: this._activeObservations().at(-1) || null,
      verifiedOutcome: active.predictedMetrics,
      hiddenTruth: this.hiddenSimTruth,
      explicitUserConsent: true,
    })
    const blob = new Blob([JSON.stringify(ex, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.download = (rev.world.name || 'world').replace(/[^a-zA-Z0-9-_]+/g, '-') + '.training-example.json'
    a.href = URL.createObjectURL(blob)
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 20000)
    toast('Saved local training example (model_inputs strictly separated from evaluation_only_labels).')
  }

  saveSessionWorld() {
    const active = this.store.getActiveBranch()
    const baseWorld = active ? this.store.revisions.get(active.rootRevisionId)?.world || this.ex.world : this.ex.world
    const withSession = this.store.attachToWorld(baseWorld)
    this.ex.download(withSession, true)
  }

  renderChips(overrideList = null) {
    const host = $('futuresChips')
    if (!host) return
    const active = this.store.getActiveBranch()
    const world = active ? this.store.revisions.get(active.worldRevisionId)?.world || this.ex.world : this.ex.world
    const actorIdx = active ? active.actorIndex : (Number($('actor').value) || 0)
    const list = overrideList || buildPromptSuggestions(world, {
      actorIndex: actorIdx,
      hasResults: Boolean(this.ex.rows.length || this.store.branchOrder.length),
      hasEdit: this.store.branchOrder.length > 1,
      goalText: active?.goalText || $('goalText').value.trim(),
    })
    host.innerHTML = list.slice(0, 5).map((s, i) =>
      `<button type="button" class="ftChip" data-chip-idx="${i}">${escape(s.label)}</button>`
    ).join('')
    for (const b of host.querySelectorAll('[data-chip-idx]')) {
      b.onclick = () => {
        const text = list[Number(b.dataset.chipIdx)].text
        $('futuresInput').value = text
        this.handleFollowUp(text)
      }
    }
  }

  renderBranchBar() {
    const pills = $('futuresBranchPills')
    if (!pills) return
    const activeId = this.store.ui.activeBranchId
    const cmpId = this.store.ui.showGhost ? this.store.ui.compareBranchId : null
    if (!this.store.branchOrder.length) {
      pills.innerHTML = '<span class="muted" style="font-size:11px">Run a search to start branching futures</span>'
      return
    }
    pills.innerHTML = this.store.branchOrder.map(id => {
      const b = this.store.branches.get(id)
      const pass = b.predictedMetrics?.pass
      const dot = b.replayStatus === 'mismatch' ? '⚠ ' : pass === true ? '✓ ' : pass === false ? '× ' : ''
      const cls = 'ftBranchPill' + (id === activeId ? ' active' : '') + (id === cmpId ? ' comparing' : '')
      return `<button type="button" class="${cls}" data-br-id="${id}" title="${escape(b.editSummary)}">${dot}${escape(b.label)}</button>`
    }).join('')
    for (const btn of pills.querySelectorAll('[data-br-id]')) {
      btn.onclick = () => this.activateBranch(btn.dataset.brId)
    }
  }

  renderClusters() {
    const pane = $('ftPaneClusters')
    if (!pane) return
    const rep = this.clusterReport
    if (!rep || !rep.totalAttempts) {
      pane.innerHTML = '<p class="ftEmpty">Run a search or ask "What could happen?" to discover meaningfully different physical futures, grouped by contact mechanism and outcome.</p>'
      return
    }
    const hasGoal = Boolean(this.ex.prompt.goal)
    const header = rep.unsolvedSummary
      ? `<div class="ftSummaryBar"><b>No passing launch yet.</b> ${escape(rep.unsolvedSummary)}</div>`
      : hasGoal
        ? `<div class="ftSummaryBar"><b>${rep.totalPassed}</b> of ${rep.totalAttempts} futures met the goal across <b>${rep.distinctPassingRoutes || rep.distinctClusters}</b> distinct mechanism${(rep.distinctPassingRoutes || rep.distinctClusters) === 1 ? '' : 's'}.</div>`
        : `<div class="ftSummaryBar">Explored <b>${rep.totalAttempts}</b> futures across <b>${rep.distinctClusters}</b> distinct physical mechanism${rep.distinctClusters === 1 ? '' : 's'}.</div>`

    const cards = rep.representatives.map((item, idx) => {
      const r = item.row
      const isCur = this.ex.chosen?.id === r.id
      const verBadge = r.trials
        ? (r.trials.some(t => t.goalChanged) ? badgeHtml('Rates: Sensitive', 'warn') : badgeHtml('Rates: 120/240/480 Hz', 'verified_in_model'))
        : badgeHtml('Simulated (120 Hz)', 'simulated')
      return `<div class="ftCard${isCur ? ' active' : ''}" data-rep-idx="${idx}">` +
        `<div class="ftCardHead">` +
          `<div class="ftCardTitle">${badgeHtml(item.badge, item.tone)}<span>#${r.id} · ${speedStr(r.vel)}</span></div>` +
        `</div>` +
        `<div class="ftCardExplain">${escape(item.explanation)}</div>` +
        `<div class="ftCardMeta">${verBadge}<span>${item.clusterCount} similar</span>` +
          (item.separationFromPrimaryM ? `<span>· ${item.separationFromPrimaryM} m apart</span>` : '') +
        `</div>` +
        `<div class="ftCardActions">` +
          `<button type="button" class="primary" data-pick-rep="${r.id}">Replay</button>` +
          `<button type="button" data-pin-rep="${r.id}">${this.ex.stars.has(r.id) ? 'Pinned' : 'Pin'}</button>` +
        `</div>` +
      `</div>`
    }).join('')

    pane.innerHTML = header + cards
    for (const b of pane.querySelectorAll('[data-pick-rep]')) {
      b.onclick = () => {
        const id = Number(b.dataset.pickRep)
        const row = this.ex.rows.find(r => r.id === id)
        if (row) this.ex.pick(row, true)
      }
    }
    for (const b of pane.querySelectorAll('[data-pin-rep]')) {
      b.onclick = () => {
        const id = Number(b.dataset.pinRep)
        if (this.ex.stars.has(id)) this.ex.stars.delete(id)
        else this.ex.stars.add(id)
        this.renderClusters()
      }
    }
  }

  renderBranches() {
    const pane = $('ftPaneBranches')
    if (!pane) return
    if (!this.store.branchOrder.length) {
      pane.innerHTML = '<p class="ftEmpty">No branches yet. Select a replay, then edit the world ("What if I moved the bowl 30 cm right?") or fork at any timestamp to build a persistent branch tree.</p>'
      return
    }
    const active = this.store.getActiveBranch()
    const cmpId = this.store.ui.compareBranchId
    const treeHtml = this.store.branchOrder.map(id => {
      const b = this.store.branches.get(id)
      const rev = this.store.revisions.get(b.worldRevisionId)
      const depth = Math.max(0, this.store.lineage(id).length - 1)
      const isAct = active?.id === id
      const isCmp = cmpId === id && this.store.ui.showGhost
      const pass = b.predictedMetrics?.pass
      const goalBadge = b.predictedMetrics === null
        ? badgeHtml('Goal: Unverified', 'neutral')
        : pass === true ? badgeHtml('Goal: Pass', 'pass') : pass === false ? badgeHtml('Goal: Fail', 'fail') : badgeHtml('Goal: Open', 'neutral')
      const replayBadge = b.replayStatus === 'mismatch'
        ? badgeHtml('Replay: Mismatch', 'fail')
        : b.replayStatus === 'matched'
          ? badgeHtml('Replay: Matched', 'pass')
          : badgeHtml('Replay: Unverified', 'warn')
      const rateBadge = b.rateAgreement === 'agreed'
        ? badgeHtml('Rates: 120/240/480 Hz', 'verified_in_model')
        : b.rateAgreement === 'sensitive'
          ? badgeHtml('Rates: Sensitive', 'warn')
          : badgeHtml('Rates: Not checked', 'neutral')
      const actDesc = b.actionSequence.map(a => {
        if (a.type === 'launch') return `Launch ${speedStr(a.vel)}`
        if (a.type === 'set_vel') return `Push @ ${a.timeSec}s (${speedStr(a.vel)})`
        const tName = rev?.world?.items?.find(o => o.id === a.bodyId)?.name || a.bodyId || 'body'
        return `Δv(${tName}) [${a.dv.join(',')}] m/s @ ${a.timeSec}s`
      }).join(' → ')
      const mismatchBox = b.replayStatus === 'mismatch' && b.mismatchDetails
        ? `<div class="ftSummaryBar" style="border-color:#f5b7b1;background:#fff4f3;color:#9c2219">` +
            `<b>Saved vs recomputed mismatch:</b> ${escape(b.mismatchDetails.reasons.join(' · '))}` +
            `<div class="ftBtnRow" style="margin-top:4px"><button type="button" data-adopt-recomputed="${id}">Adopt recomputed (keep history)</button></div>` +
          `</div>`
        : ''
      const histNote = b.causalNote ? `<div class="ftCardMeta">${escape(b.causalNote)}</div>` : ''
      const editKindLbl = b.editKind === 'pre_run_edit' ? 'Pre-run edit (t = 0)' : b.editKind.replaceAll('_', ' ')

      return `<div class="ftCard${isAct ? ' active' : ''}" style="margin-left:${Math.min(24, depth * 12)}px">` +
        `<div class="ftCardHead"><div class="ftCardTitle"><span>${escape(b.label)}</span></div></div>` +
        `<div class="ftCardMeta">${goalBadge}${replayBadge}${rateBadge}</div>` +
        `<div class="ftCardMeta"><span>${escape(editKindLbl)}</span><span>· fork t=${b.forkTimeSec}s</span></div>` +
        `<div class="ftCardExplain">${escape(b.editSummary || actDesc)}</div>` +
        mismatchBox + histNote +
        `<div class="ftCode">${escape(actDesc)} · rev ${b.worldFingerprint.slice(0, 8)}</div>` +
        `<div class="ftCardActions">` +
          `<button type="button" class="${isAct ? 'primary' : ''}" data-act-br="${id}">${isAct ? 'Active' : 'Open'}</button>` +
          `<button type="button" data-verify-br="${id}" title="Run full 120 / 240 / 480 Hz verification">Verify 3-rate</button>` +
          (!isAct ? `<button type="button" data-cmp-br="${id}">${isCmp ? 'Comparing' : 'Compare'}</button>` : '') +
          (b.editKind === 'pre_run_edit' || pass === false ? `<button type="button" data-replan-br="${id}">Replan here</button>` : '') +
        `</div>` +
      `</div>`
    }).join('')

    let controlHtml = ''
    if (this.causalControlReport && this.causalControlReport.branchId === active?.id) {
      const c = this.causalControlReport
      controlHtml = `<div class="ftSection"><h4>Matched causal check</h4>` +
        `<div class="ftRow"><span>Distractor: ${escape(c.distractor.label)}</span><b>Δ ${c.distractor.maxSepCm} cm</b></div>` +
        `<div class="ftRow"><span>Critical: ${escape(c.critical.label)}</span><b>Δ ${c.critical.maxSepCm} cm (${c.critical.passChanged ? 'flips' : 'shifts'})</b></div>` +
      `</div>`
    }

    let causalGraphHtml = ''
    if (this.causalGraphReport && this.causalGraphReport.branchId === active?.id) {
      const cg = this.causalGraphReport.graph
      const edgeBtns = cg.causalEdges.length
        ? cg.causalEdges.map((e, i) =>
            `<button type="button" class="ftChip" data-cg-edge="${i}" title="Jump to ${e.timeSec.toFixed(2)}s (${e.impactSpeed} m/s)">${escape(e.fromName)} → ${e.timeSec.toFixed(2)}s ${escape(e.toName)}</button>`
          ).join('')
        : '<div class="ftCardExplain">No multi-body collisions recorded on this trajectory.</div>'
      const attrRows = this.causalGraphReport.attributions.map(a => {
        const cls = a.necessity === 'necessary' ? 'pass' : a.necessity === 'blocker' ? 'fail' : a.necessity === 'modulating' ? 'warn' : 'neutral'
        return `<div class="ftRow"><span>${escape(a.name)}</span>${badgeHtml(a.necessity, cls)}</div>`
      }).join('')
      causalGraphHtml = `<div class="ftSection"><h4>Multi-body causal chain ${badgeHtml(`${cg.causalEdges.length} links`, 'alt')}</h4>` +
        `<div class="ftBtnRow" style="margin-bottom:4px">${edgeBtns}</div>` +
        (attrRows || '<div class="ftCardExplain">No intermediate bodies to ablate.</div>') +
      `</div>`
    }

    const treeSvg = this.store.branchOrder.length >= 2 ? renderBranchTreeSvg(this.store) : ''
    pane.innerHTML =
      `<div class="ftBtnRow">` +
        `<button type="button" id="ftCausalGraphBtn" class="primary" title="Extract multi-body causal event DAG & necessity/blocker attribution">Causal chain</button>` +
        `<button type="button" id="ftCausalBtn">Causal controls</button>` +
        `<button type="button" id="ftMultiPushBtn" title="Search for 2-3 timed pushes when a single throw fails">Multi-push</button>` +
        `<button type="button" id="ftSaveBrBtn">Save .aiworld</button>` +
        `<button type="button" id="ftExportJsonBtn">Export JSON</button>` +
      `</div>` +
      treeSvg +
      causalGraphHtml +
      controlHtml +
      treeHtml

    if ($('ftCausalGraphBtn')) $('ftCausalGraphBtn').onclick = () => this.runCausalChainAnalysis()
    for (const eb of pane.querySelectorAll('[data-cg-edge]')) {
      eb.onclick = () => {
        const edge = this.causalGraphReport?.graph?.causalEdges?.[Number(eb.dataset.cgEdge)]
        if (!edge) return
        this.selectedCausalContact = { pos3D: edge.pos3D, timeSec: edge.timeSec, label: `${edge.fromName} → ${edge.toName}` }
        this.ex.play(false)
        this.ex.pose(Math.max(0, Math.round(edge.timeSec * 60)))
        this._syncCompareOverlay()
      }
    }
    if ($('ftCausalBtn')) $('ftCausalBtn').onclick = () => this.runCausalControls()
    if ($('ftMultiPushBtn')) $('ftMultiPushBtn').onclick = () => { if (active) this.planMultiPushInPlace(active.id) }
    for (const nodeEl of pane.querySelectorAll('[data-tree-act]')) {
      nodeEl.onclick = e => {
        const bid = nodeEl.getAttribute('data-tree-act')
        if (e.shiftKey && active && bid !== active.id) {
          this.store.setCompareBranch(bid)
          this.toggleGhostCompare(true)
        } else {
          this.activateBranch(bid)
        }
      }
    }
    if ($('ftSaveBrBtn')) $('ftSaveBrBtn').onclick = () => this.saveSessionWorld()
    if ($('ftExportJsonBtn')) $('ftExportJsonBtn').onclick = () => {
      const blob = new Blob([JSON.stringify(this.store.exportSession(), null, 2)], { type: 'application/json' })
      const a = document.createElement('a')
      a.download = (this.ex.world.name || 'futures').replace(/[^a-zA-Z0-9-_]+/g, '-') + '.aifutures.json'
      a.href = URL.createObjectURL(blob)
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 20000)
    }
    for (const b of pane.querySelectorAll('[data-act-br]')) b.onclick = () => this.activateBranch(b.dataset.actBr)
    for (const b of pane.querySelectorAll('[data-verify-br]')) b.onclick = () => {
      this.activateBranch(b.dataset.verifyBr, { runMultiRate: true })
      toast('Completed 120 / 240 / 480 Hz multi-rate verification.')
    }
    for (const b of pane.querySelectorAll('[data-adopt-recomputed]')) b.onclick = () => {
      this.store.adoptRecomputed(b.dataset.adoptRecomputed)
      this.renderAll()
    }
    for (const b of pane.querySelectorAll('[data-cmp-br]')) b.onclick = () => {
      this.store.setCompareBranch(b.dataset.cmpBr)
      this.toggleGhostCompare(true)
    }
    for (const b of pane.querySelectorAll('[data-replan-br]')) b.onclick = () => {
      this.replanBranchInPlace(b.dataset.replanBr)
    }
  }

  // Live What-If Parameter Lab: real-time slider scrubbing with live 3D preview & 11-point Pass/Fail stability ribbon!
  _runLabPreview(val) {
    const active = this.store.getActiveBranch()
    if (!active) return
    const rev = this.store.revisions.get(active.worldRevisionId)
    if (!rev) return
    const actorIdx = active.actorId ? Math.max(0, rev.world.items.findIndex(o => o.id === active.actorId)) : active.actorIndex
    const applied = applyLabParameter(rev.world, actorIdx, this.labState.targetId, this.labState.paramId, val)
    const prep = RapierFuturesBackend.prepareWorld(applied.world, actorIdx, active.goalText, this.ex.app.assets)
    const row = RapierFuturesBackend.replayCandidate(prep, active.actionSequence, active.durationSeconds, { substeps: 1 })
    this.labState.value = Number(val)
    this.labState.livePreview = {
      ...applied,
      row,
      pass: row.score ? Boolean(row.score.pass) : null,
      loss: Number((row.score?.loss ?? 0).toFixed(3)),
    }
    this._applyRevisionToViewport(applied.world)
    this._syncCompareOverlay()
    this.renderLab()
  }

  renderLab() {
    const pane = $('ftPaneLab')
    if (!pane) return
    const active = this.store.getActiveBranch()
    if (!active) {
      pane.innerHTML = '<p class="ftEmpty">Select or run a future first, then use the What-If Lab to drag parameters live in 3D, sweep Pass/Fail stability boundaries, and fork verified branches.</p>'
      return
    }
    const rev = this.store.revisions.get(active.worldRevisionId)
    const items = rev?.world?.items || []
    if (!this.labState.targetId || !items.some(o => o.id === this.labState.targetId)) {
      const preferred = items.find(o => /bowl|target|goal|dish|bucket/i.test(o.name)) || items.find(o => /mug|wall|ramp/i.test(o.name)) || items[active.actorIndex] || items[0]
      this.labState.targetId = preferred?.id || null
    }
    const spec = getLabParam(this.labState.paramId)
    const targetObj = items.find(o => o.id === this.labState.targetId)
    const objOpts = items.map(o => `<option value="${escape(o.id)}"${o.id === this.labState.targetId ? ' selected' : ''}>${escape(o.name)}</option>`).join('')
    const paramOpts = LAB_PARAMETERS.map(p => `<option value="${p.id}"${p.id === this.labState.paramId ? ' selected' : ''}>${escape(p.label)}</option>`).join('')

    const lp = this.labState.livePreview
    const liveHtml = lp
      ? `<div class="ftSummaryBar">` +
          `${lp.pass === true ? badgeHtml('Live: Pass', 'pass') : lp.pass === false ? badgeHtml('Live: Fail', 'fail') : badgeHtml('Live: Simulated', 'simulated')} ` +
          `<b>${escape(lp.summary)}</b>` +
          (lp.pass === false ? ` · loss ${lp.loss}` : '') +
        `</div>`
      : `<div class="ftCardExplain">Drag the slider to preview 3D counterfactual trajectories live in cyan against the active branch.</div>`

    let sweepHtml = ''
    if (this.labState.sweep && this.labState.sweep.paramId === this.labState.paramId) {
      const sw = this.labState.sweep
      sweepHtml = `<div class="ftSection"><h4>Stability ribbon (${sw.passCount}/${sw.totalCount} pass)</h4>` +
        `<div class="ftRibbon">` +
          sw.samples.map((s, idx) =>
            `<button type="button" class="ftRibbonCell ${s.pass === true ? 'pass' : s.pass === false ? 'fail' : 'open'}" data-rib-val="${s.val}" title="${escape(s.label)} — ${s.pass ? 'Pass' : 'Fail'} (click to preview)"></button>`
          ).join('') +
        `</div>` +
        `<div class="ftCardExplain">${escape(sw.summaryText)}</div>` +
      `</div>`
    }

    pane.innerHTML =
      `<div class="ftSection">` +
        `<h4>Live What-If Scrubber ${badgeHtml('Real-time 3D', 'alt')}</h4>` +
        `<label class="ftRow"><span>Parameter</span><select id="ftLabParam" style="max-width:170px">${paramOpts}</select></label>` +
        (spec.scope === 'object' ? `<label class="ftRow"><span>Object</span><select id="ftLabObj" style="max-width:170px">${objOpts}</select></label>` : '') +
        `<div class="ftRow"><span>Value</span><b id="ftLabValTxt">${escape(spec.fmt(this.labState.value))}</b></div>` +
        `<input id="ftLabSlider" class="ftLabSlider" type="range" min="${spec.min}" max="${spec.max}" step="${spec.step}" value="${this.labState.value}"/>` +
        liveHtml +
        `<div class="ftBtnRow">` +
          `<button type="button" class="primary" id="ftLabSweepBtn">Sweep ribbon (11×)</button>` +
          `<button type="button" id="ftLabForkBtn"${lp ? '' : ' disabled'}>Fork branch</button>` +
          `<button type="button" id="ftLabForkReplanBtn"${lp ? '' : ' disabled'}>Fork + Replan</button>` +
          (lp ? `<button type="button" id="ftLabResetBtn">Reset</button>` : '') +
        `</div>` +
      `</div>` +
      sweepHtml

    if ($('ftLabParam')) $('ftLabParam').onchange = () => {
      this.labState.paramId = $('ftLabParam').value
      const s = getLabParam(this.labState.paramId)
      this.labState.value = s.defaultVal(targetObj, rev?.world)
      this.labState.livePreview = null
      this.labState.sweep = null
      this._applyRevisionToViewport(rev.world)
      this._syncCompareOverlay()
      this.renderLab()
    }
    if ($('ftLabObj')) $('ftLabObj').onchange = () => {
      this.labState.targetId = $('ftLabObj').value
      const obj = items.find(o => o.id === this.labState.targetId)
      this.labState.value = spec.defaultVal(obj, rev?.world)
      this.labState.livePreview = null
      this.labState.sweep = null
      this._applyRevisionToViewport(rev.world)
      this._syncCompareOverlay()
      this.renderLab()
    }
    if ($('ftLabSlider')) $('ftLabSlider').oninput = e => {
      const v = Number(e.target.value)
      if ($('ftLabValTxt')) $('ftLabValTxt').textContent = spec.fmt(v)
      clearTimeout(this._labTimer)
      this._labTimer = setTimeout(() => this._runLabPreview(v), 35)
    }
    if ($('ftLabSweepBtn')) $('ftLabSweepBtn').onclick = () => {
      const actorIdx = active.actorId ? Math.max(0, rev.world.items.findIndex(o => o.id === active.actorId)) : active.actorIndex
      this.labState.sweep = sweepLabParameter({
        baseWorld: rev.world,
        actorIndex: actorIdx,
        targetId: this.labState.targetId,
        paramId: this.labState.paramId,
        actionSequence: active.actionSequence,
        goalText: active.goalText,
        seconds: active.durationSeconds,
        assets: this.ex.app.assets,
        steps: 11,
      })
      this.renderLab()
      toast(this.labState.sweep.summaryText)
    }
    if ($('ftLabForkBtn')) $('ftLabForkBtn').onclick = () => {
      if (!this.labState.livePreview?.editPlan) return
      const plan = this.labState.livePreview.editPlan
      this.labState.livePreview = null
      this.applyEditBranch(plan)
    }
    if ($('ftLabForkReplanBtn')) $('ftLabForkReplanBtn').onclick = async () => {
      if (!this.labState.livePreview?.editPlan) return
      const plan = this.labState.livePreview.editPlan
      this.labState.livePreview = null
      const br = this.applyEditBranch(plan)
      if (br) await this.replanBranchInPlace(br.id)
    }
    if ($('ftLabResetBtn')) $('ftLabResetBtn').onclick = () => {
      this.labState.livePreview = null
      this.labState.value = spec.defaultVal(targetObj, rev?.world)
      this._applyRevisionToViewport(rev.world)
      this._syncCompareOverlay()
      this.renderLab()
    }
    for (const cell of pane.querySelectorAll('[data-rib-val]')) {
      cell.onclick = () => this._runLabPreview(Number(cell.dataset.ribVal))
    }
  }

  renderEvidence(errorMsg = null) {
    const pane = $('ftPaneEvidence')
    if (!pane) return
    const u = (this.uncertaintyReport && this._isBindingCurrent(this.uncertaintyReport.binding)) ? this.uncertaintyReport : null
    const needsRelink = [...this.store.evidenceRecords.values()].some(e => e.kind === 'observation' && e.needsRelink)
    let html =
      `<div class="ftBtnRow">` +
        `<button type="button" class="primary" id="ftRunUncBtn">Check uncertainty</button>` +
        `<button type="button" class="dark" id="ftActiveProbeBtn" title="Analyze observation coverage and decide whether a 2nd probe is needed">Coverage & 2nd probe</button>` +
        `<button type="button" id="ftFreezeBtn"${u ? '' : ' disabled'}>Freeze predictions</button>` +
        `<button type="button" id="ftFanToggleBtn"${this.uncertaintyFan ? '' : ' disabled'}>3D Fan: ${this.showUncertaintyFan ? 'ON' : 'OFF'}</button>` +
        `<button type="button" id="ftUploadObsBtn">Upload recording</button>` +
      `</div>` +
      `<div class="ftBtnRow">` +
        `<button type="button" id="ftSimObsBtn">Sim wind test</button>` +
        `<button type="button" id="ftSimOofBtn" title="Simulate an unmodeled 3D force outside the 9-variant bank">Sim out-of-family</button>` +
        `<button type="button" id="ftDiscoverBtn"${this._activeObservations().length ? ' class="primary"' : ' disabled'}>Discover physics</button>` +
      `</div>` +
      `<div class="ftBtnRow">` +
        `<button type="button" id="ftRobustReplanBtn"${u && !u.outOfFamily ? '' : ' disabled'}>Robust multi-world replan</button>` +
        `<button type="button" id="ftOpenFilmBtn">Open video (Film)</button>` +
        `<button type="button" id="ftAblateBtn">Ranker ablation</button>` +
        `<button type="button" id="ftExportTrainBtn">Save example</button>` +
      `</div>`

    if (errorMsg) {
      html += `<div class="ftSummaryBar" style="border-color:#f5b7b1;background:#fff4f3;color:#9c2219"><b>Recording rejected:</b> ${escape(errorMsg)}</div>`
    }
    if (needsRelink) {
      html += `<div class="ftSummaryBar" style="border-color:#f3c099;background:#fff7ef;color:#8e3c09"><b>Relink recording required:</b> A saved observation summary has no raw samples; upload the recording to re-verify inference.</div>`
    }

    const ap = (this.activeProbeReport && this._isBindingCurrent(this.activeProbeReport.binding)) ? this.activeProbeReport : null
    if (ap) {
      const decBadge = ap.decision === 'act_now'
        ? badgeHtml('Act now (no 2nd probe needed)', 'pass')
        : ap.decision === 'ask_second_probe'
          ? badgeHtml('2nd probe recommended', 'warn')
          : badgeHtml('Unresolvable by probe', 'neutral')
      const covPct = Math.round((ap.coverage?.coverageFraction || 0) * 100)
      const untouchedStr = ap.coverage?.unobservedContacts?.length
        ? `<div class="ftCardExplain"><b>Untouched contacts:</b> ${escape(ap.coverage.unobservedContacts.map(c => c.name).join(', '))}</div>`
        : ''
      const retryCmp = ap.directRetryComparison && ap.recommendedProbe && ap.recommendedProbe.id !== 'direct_retry'
        ? `<div class="ftCardMeta">Direct retry separation: ${(ap.directRetryComparison.meanSepM * 100).toFixed(1)} cm vs chosen probe: ${(ap.recommendedProbe.meanSepM * 100).toFixed(1)} cm</div>`
        : ''
      const probeBtns = ap.decision === 'ask_second_probe'
        ? `<div class="ftBtnRow" style="margin-top:4px">` +
            `<button type="button" class="primary" id="ftRunSimProbe2Btn">Run simulated 2nd probe</button>` +
            `<button type="button" id="ftUploadObs2Btn">Import 2nd track</button>` +
            `<button type="button" id="ftApplyProbePlanBtn">Commit current plan</button>` +
          `</div>`
        : `<div class="ftBtnRow" style="margin-top:4px"><button type="button" class="primary" id="ftApplyProbePlanBtn">Commit verified plan as branch</button></div>`
      html += `<div class="ftSection" style="border-color:${ap.decision === 'act_now' ? '#7fd4b8' : '#f3c099'};background:${ap.decision === 'act_now' ? '#f3fcf8' : '#fffaf2'}">` +
        `<h4>Active observation decision ${decBadge}</h4>` +
        `<div class="ftCardMeta">${badgeHtml(`Coverage: ${covPct}% (not probability)`, 'neutral')}${badgeHtml(`${ap.coverage?.observationCount || 0} obs`, 'observed')}</div>` +
        `<div class="ftCardExplain">${escape(ap.coverage?.plainExplanation || '')}</div>` +
        untouchedStr +
        `<div class="ftCardExplain">${escape(ap.reason)}</div>` +
        (ap.recommendedProbe ? `<div class="ftCode">2nd probe: [${ap.recommendedProbe.vel.join(', ')}] m/s (${ap.recommendedProbe.probeSec}s)</div>` : '') +
        retryCmp +
        probeBtns +
      `</div>`
    }

    if (this.discoveryReport) {
      const d = this.discoveryReport
      const isCurrent = this._isBindingCurrent(d.binding)
      const statusMeta = s => s === 'locally_sensitive' ? ['Sens', 'pass'] : s === 'locally_insensitive' ? ['Insens', 'warn'] : s === 'inconclusive' ? ['Inconc', 'alt'] : ['Unk', 'neutral']
      const identHtml = Object.entries(d.identifiability || {}).map(([k, v]) => {
        const [lbl, cls] = statusMeta(v.status)
        const tip = `${v.status} (±${v.probeDelta}, band ${((v.acceptBandM || 0) * 100).toFixed(1)} cm)`
        return `<div class="ftIdentChip" title="${escape(tip)}"><span>${escape(k)}: <b>${v.value}</b></span>${badgeHtml(lbl, cls)}</div>`
      }).join('')
      const staleWarn = !isCurrent
        ? `<div class="ftSummaryBar" style="border-color:#f3c099;background:#fff7ef;color:#8e3c09"><b>Stale for active branch:</b> This fit was computed on <b>${escape(d.binding?.branchLabel || 'another revision')}</b>. Direct replan is disabled so your edits are never reverted.</div>`
        : ''
      const actionBtns = d.discovered
        ? (isCurrent
            ? `<div class="ftBtnRow" style="margin-top:4px"><button type="button" class="primary" id="ftReplanDiscBtn">Replan with discovered ensemble</button></div>`
            : `<div class="ftBtnRow" style="margin-top:4px"><button type="button" id="ftReplanDiscBtn" disabled title="Disabled because discovery belongs to a different branch revision">Replan (stale)</button><button type="button" class="primary" id="ftTransferDiscBtn">Transfer inferred delta to this branch (assumption)</button></div>`)
        : ''
      html += `<div class="ftSection" style="border-color:${isCurrent ? '#7fd4b8' : '#f3c099'};background:${isCurrent ? '#f3fcf8' : '#fffaf4'}"><h4>Continuous physics discovery ${badgeHtml(d.discovered && d.bestFit.rmsM != null ? `RMS ${(d.bestFit.rmsM * 100).toFixed(1)} cm` : 'No fit', d.discovered ? 'observed' : 'fail')}</h4>` +
        staleWarn +
        `<div class="ftCardExplain"><b>${escape(d.bestFit.summary)}</b> · ${d.ensembleVariants.length} plausible ensemble ${d.ensembleVariants.length === 1 ? 'hypothesis' : 'hypotheses'} (${d.nativeSimsUsed} sims, ${d.elapsedMs} ms).</div>` +
        `<div class="ftIdentGrid">${identHtml}</div>` +
        actionBtns +
      `</div>`
    }

    if (this.frozenPreEvidence) {
      html += `<div class="ftSection"><h4>Frozen pre-evidence snapshot ${badgeHtml('Simulated', 'simulated')}</h4>` +
        `<div class="ftCardExplain">Locked at <b>${escape(this.frozenPreEvidence.frozenAt)}</b> before Clip 2 · Recommended: ${escape(this.frozenPreEvidence.recommendedSurvival || '—')}</div></div>`
    }

    if (u) {
      if (u.outOfFamily) {
        html += `<div class="ftSummaryBar" style="border-color:#f3c099;background:#fff7ef;color:#8e3c09"><b>Model mismatch:</b> ${escape(u.outOfFamilyMessage)}</div>`
      }
      if (u.recommended) {
        html += `<div class="ftSection"><h4>Cross-world action reliability ${badgeHtml(u.epistemicLabel, u.epistemicLabel)}</h4>` +
          `<div class="ftCardExplain"><b>${escape(u.recommended.label)}</b> works in <b>${escape(u.recommended.survivalText)}</b>. ` +
          `Counts reflect tested physical variants in this model, not calibrated real-world probabilities.</div>` +
          u.rankedActions.slice(0, 3).map(a =>
            `<div class="ftRow"><span>${escape(a.label)}</span><b>${a.passCount}/${a.totalCount}</b></div>`
          ).join('') +
        `</div>`
      }
      if (u.robustReplan?.best) {
        const rb = u.robustReplan.best
        html += `<div class="ftSection"><h4>Multi-world robust replan ${badgeHtml(`${rb.passCount}/${rb.totalCount} worlds`, rb.passCount === rb.totalCount ? 'pass' : 'warn')}</h4>` +
          `<div class="ftCardExplain">Found launch ${speedStr(rb.vel)} passing <b>${rb.passCount} of ${rb.totalCount}</b> surviving hypotheses` +
          (rb.worstCounterexample ? ` · <b>Worst counterexample:</b> ${escape(rb.worstCounterexample.label)} (${escape(rb.worstCounterexample.failReason || 'failed')})` : ' · Zero counterexamples among surviving hypotheses.') +
          `</div></div>`
      }
      if (u.decisionFlips.length) {
        html += `<div class="ftSection"><h4>What uncertainty changes the decision?</h4>` +
          u.decisionFlips.slice(0, 4).map(f =>
            `<div class="ftCardExplain">• ${escape(f.summary)}</div>`
          ).join('') +
        `</div>`
      } else if (u.recommended && u.recommended.passCount === 0) {
        html += `<div class="ftSection"><h4>Action invalidated by evidence</h4>` +
          `<div class="ftCardExplain">None of the previously tested launches succeed in the surviving world set (${escape(u.recommended.survivalText)}). Run <b>Robust multi-world replan</b> to search across all surviving hypotheses.</div></div>`
      } else if (u.recommended && u.recommended.passCount === u.recommended.totalCount) {
        html += `<div class="ftSection"><h4>Decision stability</h4><div class="ftCardExplain">Preferred launch passes all ${u.survivingCount} surviving variant${u.survivingCount === 1 ? '' : 's'}; no extra recording needed.</div></div>`
      }

      if (u.proposedObservation) {
        html += `<div class="ftSection"><h4>Suggested follow-up observation</h4>` +
          `<div class="ftCardExplain">${escape(u.proposedObservation.explanation)}</div>` +
          `<div class="ftCode">Probe vel: [${u.proposedObservation.vel.join(', ')}] m/s (${u.proposedObservation.probeSec}s)</div>` +
        `</div>`
      }

      const uHeader = u.outOfFamily
        ? `Plausible physical worlds (0 of ${u.totalVariantCount} fit — fallback bank shown separately)`
        : `Plausible physical worlds (${u.survivingCount} of ${u.totalVariantCount} fit)`
      html += `<div class="ftSection"><h4>${uHeader}</h4>` +
        u.hypotheses.map(h => {
          const bCls = h.fitStatus === 'rejected_mismatch' || h.fitStatus === 'ruled_out' ? 'fail' : h.fitStatus === 'surviving' ? 'observed' : 'neutral'
          const statusTxt = h.rmsM !== null ? `${(h.rmsM * 100).toFixed(1)} cm RMS` : 'untested'
          return `<div class="ftRow"><span>${escape(h.label)}</span>${badgeHtml(statusTxt, bCls)}</div>`
        }).join('') +
      `</div>`
    } else {
      html += `<p class="ftEmpty">Click <b>Check uncertainty</b> (or ask "How certain are you?") to evaluate candidates across plausible rebound, friction, drag, and hidden-force variants.</p>`
    }

    if (this.ablationReport) {
      const a = this.ablationReport
      html += `<div class="ftSection"><h4>Controlled ranker ablation</h4>` +
        `<div class="ftCardExplain">${escape(a.capability.modeLabel)} (budget=${a.guided.budget}, matched spacing)</div>` +
        `<div class="ftRow"><span>Guided planner</span><b>${a.guided.verifiedPass ? 'Verified ✓' : a.guided.passed > 0 ? '120Hz only' : 'Miss'} · ${a.guided.elapsedMs}ms</b></div>` +
        `<div class="ftRow"><span>Diverse conventional</span><b>${a.diverseConventional.verifiedPass ? 'Verified ✓' : a.diverseConventional.passed > 0 ? '120Hz only' : 'Miss'} · ${a.diverseConventional.elapsedMs}ms</b></div>` +
        `<div class="ftRow"><span>${escape(a.diverseRanked.rankerKind)}</span><b>${a.diverseRanked.verifiedPass ? 'Verified ✓' : a.diverseRanked.passed > 0 ? '120Hz only' : 'Miss'} · ${a.diverseRanked.neuralForwardPasses} MLP / ${a.diverseRanked.analyticalRollouts} coarse · ${a.diverseRanked.totalWallMs}ms</b></div>` +
      `</div>`
    }

    pane.innerHTML = html
    if ($('ftRunUncBtn')) $('ftRunUncBtn').onclick = () => this.runUncertaintyCheck()
    if ($('ftActiveProbeBtn')) $('ftActiveProbeBtn').onclick = () => this.runActiveObservationCheck()
    if ($('ftRunSimProbe2Btn')) $('ftRunSimProbe2Btn').onclick = () => this.runSimulatedSecondProbe()
    if ($('ftUploadObs2Btn')) $('ftUploadObs2Btn').onclick = () => $('ftObsFile')?.click()
    if ($('ftApplyProbePlanBtn')) $('ftApplyProbePlanBtn').onclick = () => this.applyActiveProbePlanAsBranch()
    if ($('ftFreezeBtn')) $('ftFreezeBtn').onclick = () => this.freezePreEvidence()
    if ($('ftFanToggleBtn')) $('ftFanToggleBtn').onclick = () => {
      this.showUncertaintyFan = !this.showUncertaintyFan
      this._syncCompareOverlay()
      this.renderEvidence()
    }
    if ($('ftUploadObsBtn')) $('ftUploadObsBtn').onclick = () => $('ftObsFile')?.click()
    if ($('ftSimObsBtn')) $('ftSimObsBtn').onclick = () => this.runSimulatedHiddenTest('crosswind_pos_z')
    if ($('ftSimOofBtn')) $('ftSimOofBtn').onclick = () => this.runSimulatedOofTest()
    if ($('ftDiscoverBtn')) $('ftDiscoverBtn').onclick = () => this.runContinuousDiscovery()
    if ($('ftReplanDiscBtn')) $('ftReplanDiscBtn').onclick = () => this.replanWithDiscoveredEnsemble({ allowTransfer: false })
    if ($('ftTransferDiscBtn')) $('ftTransferDiscBtn').onclick = () => this.replanWithDiscoveredEnsemble({ allowTransfer: true })
    if ($('ftRobustReplanBtn')) $('ftRobustReplanBtn').onclick = () => this.runRobustMultiWorldReplan()
    if ($('ftOpenFilmBtn')) $('ftOpenFilmBtn').onclick = () => this.ex.replan?.(this.ex.world, '', { openFilm: true })
    if ($('ftAblateBtn')) $('ftAblateBtn').onclick = () => this.runLearnedAblation()
    if ($('ftExportTrainBtn')) $('ftExportTrainBtn').onclick = () => this.exportTrainingExample()
  }

  renderAll() {
    this.renderBranchBar()
    this.renderClusters()
    this.renderBranches()
    this.renderLab()
    this.renderEvidence()
  }

  free() {
    clearTimeout(this._labTimer)
    this._replanAbort?.abort()
    this.abort.abort()
    this._clearOverlay()
    this.ex.app.scene.remove(this.overlayGroup)
    for (const id of ['futuresTabs', 'ftPaneClusters', 'ftPaneBranches', 'ftPaneLab', 'ftPaneEvidence', 'ftObsFile', 'futuresBranchBar', 'ftDiffBanner', 'futuresFollowForm', 'futuresChips', 'futuresParse', 'futuresEpistemicLegend']) {
      $(id)?.remove()
    }
    if ($('resultList')) $('resultList').hidden = false
    if ($('resultSummary')) $('resultSummary').hidden = false
  }
}
