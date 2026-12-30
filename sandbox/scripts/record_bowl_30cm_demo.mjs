// Milestone 2: Repeatable real-UI visual proof of the 3-step Bowl +30 cm recovery flow
// + 2nd independently authored procedural scene recovery + clean save/reopen verification.
//
// Outputs (written to AFTERIMAGE_DEMO_OUT or ../outputs_futures_v2):
//   - Bowl-30cm-UI.aiworld            (saved from the real UI, reloadable with 0 warnings)
//   - demo_bowl_30cm_recovery.mp4     (uninterrupted real-UI H.264 screen capture)
//   - shot_bowl_1_orig.png
//   - shot_bowl_2_moved_fail.png
//   - shot_bowl_3_replanned_pass.png
//   - shot_bowl_4_reopened.png
//   - milestone2_scenes.json          (exact branch telemetry for Bowl + 2nd independent scene)

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { openBrowser } from '../test-env.mjs'
import { initPhysics } from '../src/physics.js'
import { buildPrompt } from '../src/world-prompt.js'
import { serializeWorld, readWorld, project } from '../src/interchange.js'
import { FuturesStore } from '../src/futures-store.js'
import { RapierFuturesBackend } from '../src/futures-backend.js'
import { interpretFollowUp } from '../src/futures-intents.js'
import { automaticLimits, planner } from '../src/planner.js'

const here = dirname(fileURLToPath(import.meta.url))
const sandboxDir = resolve(here, '..')
const outDir = process.env.AFTERIMAGE_DEMO_OUT || resolve(sandboxDir, '..', 'outputs_futures_v2')
const vidTmpDir = resolve(outDir, '_video_tmp')
mkdirSync(outDir, { recursive: true })
mkdirSync(vidTmpDir, { recursive: true })

const appUrl = pathToFileURL(resolve(sandboxDir, 'dist/Afterimage.html')).href
const glbPath = resolve(sandboxDir, 'examples/Tabletop-room.glb')
const goalText = 'Get the ball into the bowl without touching the mug'
const savedAiworldPath = resolve(outDir, 'Bowl-30cm-UI.aiworld')

const summary = {
  recordedAt: new Date().toISOString(),
  bowlScene: {},
  secondIndependentScene: {},
}

console.log('=== Part A: 3-Step Bowl +30 cm Recovery in Real UI (with uninterrupted video capture) ===')
const browser = await openBrowser()
let rawVideoPath = null
const errors = []

try {
  const ctx = await browser.newContext({
    viewport: { width: 1280, height: 720 },
    acceptDownloads: true,
    recordVideo: { dir: vidTmpDir, size: { width: 1280, height: 720 } },
  })
  const page = await ctx.newPage()
  page.setDefaultTimeout(30000)
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()) })
  page.on('pageerror', e => errors.push('pageerror: ' + e.message))

  // 1. Open offline standalone Afterimage.html & import Tabletop-room.glb
  await page.goto(appUrl + '#editor')
  await page.locator('#boot').waitFor({ state: 'hidden' })
  await page.setInputFiles('#picker', glbPath)
  await page.locator('#confirmImport').waitFor({ state: 'visible' })
  await page.locator('#confirmImport').click()
  await page.locator('#foundAskInput').waitFor({ state: 'visible', timeout: 30000 })
  await page.waitForTimeout(400)

  // 2. Ask goal -> 256-future search -> pick passing shot -> verify 120/240/480 Hz
  await page.locator('#foundAskInput').fill(goalText)
  await page.locator('#foundAskForm button[type="submit"]').click()
  await page.waitForFunction(
    () => !document.querySelector('#runBatch').hidden && !document.querySelector('#applyLaunch').disabled,
    null,
    { timeout: 120000 }
  )
  await page.locator('[data-ft-tab="branches"]').click()
  await page.waitForFunction(() => document.querySelectorAll('#ftPaneBranches .ftCard').length >= 1)

  // Verify Branch 1 at 120/240/480 Hz explicitly
  await page.locator('#ftPaneBranches .ftCard.active [data-verify-br]').first().click()
  await page.waitForFunction(() => /Rates:\s*120\/240\/480 Hz/i.test(document.querySelector('#ftPaneBranches .ftCard.active')?.innerText || ''))
  const br1Text = await page.locator('#ftPaneBranches .ftCard.active').first().innerText()
  console.log('   Branch 1:', br1Text.replace(/\s+/g, ' '))
  assert.match(br1Text, /Goal:\s*Pass/i)
  assert.match(br1Text, /Replay:\s*Matched/i)
  assert.match(br1Text, /Rates:\s*120\/240\/480 Hz/i)

  // Play a moment of Branch 1 so the viewer sees the Ball arc cleanly into the Bowl
  await page.locator('#watch').click()
  await page.waitForTimeout(1400)
  await page.locator('#watch').click()
  await page.screenshot({ path: resolve(outDir, 'shot_bowl_1_orig.png') })

  // 3. Edit: "What if I moved the bowl 30 cm to the right?"
  await page.locator('#futuresInput').fill('What if I moved the bowl 30 cm to the right?')
  await page.locator('#futuresAsk').click()
  await page.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 2)
  await page.waitForTimeout(400)

  const br2Text = await page.locator('#ftPaneBranches .ftCard.active').first().innerText()
  const diff2Text = await page.locator('#ftDiffBanner').innerText()
  console.log('   Branch 2:', br2Text.replace(/\s+/g, ' '))
  console.log('   Diff banner (2 vs 1):', diff2Text.replace(/\s+/g, ' '))
  assert.match(br2Text, /Goal:\s*Fail/i, 'Moving bowl 30 cm right must make the original launch fail!')
  assert.match(br2Text, /Replay:\s*Matched/i)
  assert.match(br2Text, /Rates:\s*120\/240\/480 Hz/i)
  assert.match(br2Text, /Pre-run edit \(t = 0\)/i)
  assert.match(diff2Text, /Pre-run edit \(t = 0\)/i)

  // Play a moment of Branch 2 (Ghost Compare shows Original vs Moved Bowl miss!)
  await page.locator('#watch').click()
  await page.waitForTimeout(1400)
  await page.locator('#watch').click()
  await page.screenshot({ path: resolve(outDir, 'shot_bowl_2_moved_fail.png') })

  // 4. Replan IN PLACE: "Find a way that survives the change"
  await page.locator('#futuresInput').fill('Find a way that survives the change')
  await page.locator('#futuresAsk').click()
  await page.waitForFunction(
    () => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 3,
    null,
    { timeout: 120000 }
  )
  await page.waitForTimeout(400)

  const br3Text = await page.locator('#ftPaneBranches .ftCard.active').first().innerText()
  const diff3Text = await page.locator('#ftDiffBanner').innerText()
  console.log('   Branch 3:', br3Text.replace(/\s+/g, ' '))
  console.log('   Diff banner (3 vs 2):', diff3Text.replace(/\s+/g, ' '))
  assert.match(br3Text, /Goal:\s*Pass/i, 'In-place replan must pass on the moved bowl!')
  assert.match(br3Text, /Replay:\s*Matched/i)
  assert.match(br3Text, /Rates:\s*120\/240\/480 Hz/i)
  assert.equal(await page.locator('#futuresBranchPills .ftBranchPill').count(), 3, 'All 3 branches must be preserved together in one tree!')

  // Play Branch 3 with Ghost Compare showing old failing shot vs new passing shot!
  await page.locator('#watch').click()
  await page.waitForTimeout(1600)
  await page.locator('#watch').click()
  await page.screenshot({ path: resolve(outDir, 'shot_bowl_3_replanned_pass.png') })

  // 5. Save .aiworld directly from the real UI
  const dlP = page.waitForEvent('download')
  await page.locator('#ftSaveSessionBtn').click()
  const dl = await dlP
  copyFileSync(await dl.path(), savedAiworldPath)
  await page.waitForTimeout(400)

  rawVideoPath = await page.video().path()
  await page.close()
  await ctx.close()

  // 6. Reopen Bowl-30cm-UI.aiworld in a completely FRESH clean browser context!
  console.log('   Reopening Bowl-30cm-UI.aiworld in a fresh clean browser context...')
  const ctx2 = await browser.newContext({ viewport: { width: 1280, height: 720 } })
  const page2 = await ctx2.newPage()
  page2.setDefaultTimeout(30000)
  page2.on('console', m => { if (m.type() === 'error') errors.push('reopen console: ' + m.text()) })
  page2.on('pageerror', e => errors.push('reopen pageerror: ' + e.message))

  await page2.goto(appUrl + '#editor')
  await page2.locator('#boot').waitFor({ state: 'hidden' })
  await page2.setInputFiles('#picker', savedAiworldPath)
  await page2.waitForFunction(() => Number(document.querySelector('#count').textContent) >= 7)
  await page2.locator('#explore').click()
  await page2.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length === 3)
  await page2.waitForTimeout(400)

  const reopenToast = await page2.locator('#toast').innerText()
  assert.ok(!/mismatch|warning|error/i.test(reopenToast), 'Clean reopen must have ZERO warnings! Got: ' + reopenToast)
  assert.equal(await page2.locator('#goalText').inputValue(), goalText, 'Goal text must be restored on reopen')
  assert.equal(await page2.locator('#watch').isDisabled(), false, 'Watch button must be enabled immediately on reopen')

  await page2.locator('[data-ft-tab="branches"]').click()
  // Click & verify 3-rate on EVERY branch in the reopened tree!
  const reopenedCards = []
  const pillCount = await page2.locator('#futuresBranchPills .ftBranchPill').count()
  assert.equal(pillCount, 3)
  for (let i = 0; i < pillCount; i++) {
    await page2.locator('#futuresBranchPills .ftBranchPill').nth(i).click()
    await page2.waitForTimeout(250)
    await page2.locator('#ftPaneBranches .ftCard.active [data-verify-br]').first().click()
    await page2.waitForFunction(() => /Rates:\s*120\/240\/480 Hz/i.test(document.querySelector('#ftPaneBranches .ftCard.active')?.innerText || ''))
    const txt = (await page2.locator('#ftPaneBranches .ftCard.active').first().innerText()).replace(/\s+/g, ' ')
    assert.match(txt, /Replay:\s*Matched/i)
    assert.match(txt, /Rates:\s*120\/240\/480 Hz/i)
    reopenedCards.push(txt)
  }
  await page2.screenshot({ path: resolve(outDir, 'shot_bowl_4_reopened.png') })
  await page2.close()
  await ctx2.close()

  assert.equal(errors.length, 0, 'Expected zero errors during Bowl 30cm UI demo: ' + errors.join('\n'))

  // Convert uninterrupted WebM to clean H.264 MP4
  const mp4Path = resolve(outDir, 'demo_bowl_30cm_recovery.mp4')
  execFileSync('ffmpeg', [
    '-y', '-i', rawVideoPath,
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-movflags', '+faststart',
    mp4Path,
  ], { stdio: 'ignore' })
  rmSync(vidTmpDir, { recursive: true, force: true })

  const savedJson = JSON.parse(readFileSync(savedAiworldPath, 'utf8'))
  const fut = savedJson.world.context.extensions.futures
  summary.bowlScene = {
    savedFile: 'Bowl-30cm-UI.aiworld',
    videoFile: 'demo_bowl_30cm_recovery.mp4',
    reopenToast,
    branchCount: fut.branches.length,
    branches: fut.branches.map(b => ({
      id: b.id,
      label: b.label,
      editKind: b.editKind,
      pass: b.predictedMetrics?.pass,
      replayStatus: b.replayStatus,
      rateAgreement: b.rateAgreement,
      vel: b.actionSequence[0]?.vel,
    })),
    reopenedVerifiedCards: reopenedCards,
  }
  console.log('   Saved Bowl-30cm-UI.aiworld & demo_bowl_30cm_recovery.mp4 cleanly!')
} finally {
  await browser.close()
}

console.log('=== Part B: Second Independently Authored Procedural Scene (Original Pass -> Edit Fail -> Replan Pass -> Clean Reopen) ===')
await initPhysics()
const built = buildPrompt('A red ball, a 1.4 m tall wall 3.2 m away and a blue target 3.2 m beyond the wall. Hit the target without touching the wall.', 77)
const world2 = built.world
const actorIdx2 = world2.items.findIndex(o => o.dynamic)
const goal2 = built.goal || 'Hit the target without touching the wall'
const prep2 = RapierFuturesBackend.prepareWorld(world2, actorIdx2, goal2, new Map())
const lim2 = automaticLimits(world2, prep2.compiled.goal, 4)
const plan2 = planner(world2, prep2.compiled.goal, { count: 160, ...lim2, seconds: 4 })
let rows2 = []
for (let r = 0; r < 3; r++) {
  const acts = plan2(r, rows2)
  if (!acts?.length) break
  rows2.push(...RapierFuturesBackend.previewBatch(prep2, acts, 4))
}
const origPass2 = rows2.find(r => r.id !== 0 && r.score?.pass)
assert.ok(origPass2, '2nd independent scene must have a passing initial launch')

const seq2Orig = [{ type: 'launch', tick: 0, vel: [...origPass2.vel] }]
const rep2Orig = RapierFuturesBackend.replayCandidate(prep2, seq2Orig, 4)
const ver2Orig = RapierFuturesBackend.verifyResult(prep2, seq2Orig, rep2Orig, 4)
assert.equal(ver2Orig.status, 'multi_rate_verified', '2nd scene original launch must verify at 120/240/480 Hz')

// Edit: Move the Target 1.8 m right -> same launch fails!
const editIntent2 = interpretFollowUp('What if I moved the target 1.8 m to the right?', { world: world2, actorIndex: actorIdx2 })
assert.equal(editIntent2.ok, true)
const modWorld2 = editIntent2.editPlan.apply(world2)
const modPrep2 = RapierFuturesBackend.prepareWorld(modWorld2, actorIdx2, goal2, new Map())
const rep2Fail = RapierFuturesBackend.replayCandidate(modPrep2, seq2Orig, 4)
const ver2Fail = RapierFuturesBackend.verifyResult(modPrep2, seq2Orig, rep2Fail, 4)
assert.equal(rep2Fail.score.pass, false, 'Moving target 1.8 m right must make original launch fail!')
assert.equal(ver2Fail.status, 'multi_rate_verified', '2nd scene failure must verify at 120/240/480 Hz')

// Replan on modified world -> verified replacement pass!
const modLim2 = automaticLimits(modWorld2, modPrep2.compiled.goal, 4)
const modPlan2 = planner(modWorld2, modPrep2.compiled.goal, { count: 192, ...modLim2, seconds: 4 })
let modRows2 = []
for (let r = 0; r < 3; r++) {
  const acts = modPlan2(r, modRows2)
  if (!acts?.length) break
  modRows2.push(...RapierFuturesBackend.previewBatch(modPrep2, acts, 4))
}
let win2 = null, win2Ver = null, win2Rep = null
for (const cand of modRows2.filter(r => r.id !== 0 && r.score?.pass)) {
  const seq = [{ type: 'launch', tick: 0, vel: [...cand.vel] }]
  const rep = RapierFuturesBackend.replayCandidate(modPrep2, seq, 4)
  const ver = RapierFuturesBackend.verifyResult(modPrep2, seq, rep, 4)
  if (ver.status === 'multi_rate_verified') { win2 = cand; win2Ver = ver; win2Rep = rep; break }
}
assert.ok(win2, '2nd independent scene must find a 120/240/480 Hz verified replacement launch!')

// Store all 3 branches -> serialize -> reload -> confirm 0 warnings & matched checksums!
const st2 = new FuturesStore()
const r2a = st2.addRevision(world2, new Map(), { label: 'Original procedural scene', editSummary: 'Initial build' })
const r2b = st2.addRevision(modWorld2, new Map(), { parentId: r2a.id, label: editIntent2.editPlan.summary, editSummary: editIntent2.editPlan.summary, editKind: 'pre_run_edit' })
const b2a = st2.addBranch({ worldRevisionId: r2a.id, label: '1. Original', editKind: 'root', actorId: world2.items[actorIdx2].id, actorIndex: actorIdx2, actionSequence: seq2Orig, goalText: goal2, durationSeconds: 4, verificationStatus: ver2Orig.status, predictedMetrics: RapierFuturesBackend.measureEvents(prep2, rep2Orig) })
const b2b = st2.addBranch({ parentId: b2a.id, worldRevisionId: r2b.id, label: '2. Target +90cm (same shot)', editKind: 'pre_run_edit', actorId: modWorld2.items[actorIdx2].id, actorIndex: actorIdx2, actionSequence: seq2Orig, goalText: goal2, durationSeconds: 4, verificationStatus: ver2Fail.status, predictedMetrics: RapierFuturesBackend.measureEvents(modPrep2, rep2Fail) })
const b2c = st2.addBranch({ parentId: b2b.id, worldRevisionId: r2b.id, label: '3. Replanned', editKind: 'replan', actorId: modWorld2.items[actorIdx2].id, actorIndex: actorIdx2, actionSequence: [{ type: 'launch', tick: 0, vel: [...win2.vel] }], goalText: goal2, durationSeconds: 4, verificationStatus: win2Ver.status, predictedMetrics: RapierFuturesBackend.measureEvents(modPrep2, win2Rep) })

const ser2 = await serializeWorld(st2.attachToWorld(world2), new Map())
const parsed2 = await readWorld(JSON.parse(ser2))
const proj2 = project(parsed2.world, parsed2.assets)
const st2Reload = new FuturesStore()
const imp2 = st2Reload.importSession(proj2.context.extensions.futures, proj2, parsed2.assets)
assert.equal(imp2.ok, true, '2nd independent scene reload must have zero mismatches')
assert.equal(st2Reload.branchOrder.length, 3)

summary.secondIndependentScene = {
  worldName: world2.name,
  goalText: goal2,
  edit: editIntent2.editPlan.summary,
  cleanReloadZeroWarnings: imp2.ok,
  branches: [
    { label: b2a.label, pass: rep2Orig.score.pass, status: ver2Orig.status, vel: origPass2.vel },
    { label: b2b.label, pass: rep2Fail.score.pass, status: ver2Fail.status, vel: origPass2.vel },
    { label: b2c.label, pass: win2Rep.score.pass, status: win2Ver.status, vel: win2.vel },
  ],
}

writeFileSync(resolve(outDir, 'milestone2_scenes.json'), JSON.stringify(summary, null, 2))
console.log('   2nd independent scene verified (Original Pass -> Target +1.8 m Fail -> Replan Pass, all 120/240/480 Hz, clean reload)!')
console.log('MILESTONE 2 VISUAL PROOF & INDEPENDENT SCENE VERIFICATION COMPLETE!')
