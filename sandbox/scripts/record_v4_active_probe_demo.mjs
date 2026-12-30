// Section 4 Real-UI Deliverable Generator:
//   1. Copies rebuilt standalone offline app -> outputs_futures_v3/Afterimage-Futures-v4.html
//   2. Drives the REAL Afterimage Futures UI in headless Chromium (1280x720) to produce:
//        - outputs_futures_v3/Active-probe-beyond-wall.aiworld
//            (Obs 1 -> unobserved extrapolation highlight -> 2nd probe -> joint model update ->
//             verified 120/240/480 Hz revised branch; hidden World B strictly withheld!)
//        - outputs_futures_v3/Act-now-no-second-probe.aiworld
//            ("Don't waste my time" control: shared robust action succeeds across all consistent
//             alternatives -> "Act now (no 2nd probe needed)"!)
//        - outputs_futures_v3/demo_v4_active_observation_60s.mp4
//            (Single uninterrupted ~50-60s silent real-UI H.264 screen recording of BOTH workflows!)
//        - Key full-res screenshots in outputs_futures_v3/demo_frames/ for visual inspection!
//   3. Independently reopens BOTH saved .aiworld files in fresh Chromium tabs with 0 warnings/errors
//      AND independently replays the Beyond-the-wall revised branch against the WITHHELD true World B
//      at 120 / 240 / 480 Hz!

import assert from 'node:assert/strict'
import { copyFileSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { execFileSync } from 'node:child_process'
import { chromium } from 'playwright'
import { initPhysics } from '../src/physics.js'
import { buildPrompt } from '../src/world-prompt.js'
import { emptySystems } from '../src/systems.js'
import { serialize } from '../src/document.js'
import { RapierFuturesBackend } from '../src/futures-backend.js'
import { createObservationProvider } from '../src/futures-probe-engine.js'

const here = dirname(fileURLToPath(import.meta.url))
const sandboxDir = resolve(here, '..')
const outDir = process.env.AFTERIMAGE_V4_OUT || resolve(sandboxDir, '..', 'outputs_futures_v3')
const framesDir = resolve(outDir, 'demo_frames')
const tmpDir = resolve(outDir, '_tmp_inputs')
mkdirSync(outDir, { recursive: true })
mkdirSync(framesDir, { recursive: true })
mkdirSync(tmpDir, { recursive: true })

await initPhysics()

// 1. Copy rebuilt standalone offline HTML -> outputs_futures_v3/Afterimage-Futures-v4.html
const distHtml = resolve(sandboxDir, 'dist', 'Afterimage.html')
const v4Html = resolve(outDir, 'Afterimage-Futures-v4.html')
copyFileSync(distHtml, v4Html)
console.log('Copied standalone offline HTML ->', v4Html)

// 2. Prepare two clean base worlds + strictly isolated hidden-truth observation providers!
//    (The UI ONLY receives the nominal base world + isolated observation JSON files!)
const wallBuild = buildPrompt(
  'A red ball, a 1.5 m tall wall 3.5 m away and a blue target 4.0 m beyond the wall. Hit the target without touching the wall.',
  4041
)
const wallBaseWorld = wallBuild.world
wallBaseWorld.name = 'Beyond-the-Wall'
const wallGoal = wallBuild.goal || 'Hit the target without touching the wall'
const ballX = wallBaseWorld.items[0].pos[0]
const targX = wallBaseWorld.items.find(o => /target/i.test(o.name)).pos[0]
const spanX = targX - ballX

// Withheld hidden World B: uniform drift + localized crosswind band strictly BEYOND the wall!
const hiddenWorldB = structuredClone(wallBaseWorld)
hiddenWorldB.systems = emptySystems()
hiddenWorldB.systems.fields.push({ id: 'base-wind', type: 'acceleration', enabled: true, center: [0, 1, 0], size: [50, 50, 50], acceleration: [1.2, 0, -2.5] })
hiddenWorldB.systems.fields.push({ id: 'hidden-band', type: 'acceleration', enabled: true, center: [ballX + 0.77 * spanX, 1.0, 0], size: [0.40 * Math.abs(spanX), 12, 12], acceleration: [0, 0, 6.5] })

const provWallB = createObservationProvider(hiddenWorldB, 0, { seed: 701, noiseStdM: 0.003 })
const obsWall1 = provWallB.observe([2.8, 1.9, 0], { durationSec: 1.3, sourceName: 'Clip 1 (short throw before wall)' })

// Base world B: "Don't waste my time" shared-robust control (wide target -> act_now immediately!)
const controlBaseWorld = {
  name: 'Wide-Target-Control',
  gravity: 9.81,
  floor: true,
  systems: emptySystems(),
  items: [
    { id: 'ball', name: 'Ball', kind: 'Ball', pos: [0, 0.3, 0], size: [0.5, 0.5, 0.5], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#ff5a15', dynamic: true, mass: 1, friction: 0.4, bounce: 0.3, drag: 0.04 },
    { id: 'zone', name: 'Target', kind: 'Box', pos: [3.0, 0.5, 0], size: [1.8, 1.0, 3.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#1d74e0', dynamic: false, mass: 1, friction: 0.4, bounce: 0.3, drag: 0 },
  ],
}
const controlGoal = 'Hit Target'
const provCtrl = createObservationProvider(controlBaseWorld, 0, { seed: 702, noiseStdM: 0.003 })
const obsCtrl1 = provCtrl.observe([2.0, 1.5, 0], { durationSec: 0.9, sourceName: 'Clip 1 (control throw)' })

// Serialize base worlds as clean .afterimage inputs (no hidden fields!) and Obs 1 JSONs
const wallBasePath = resolve(tmpDir, 'beyond_wall_base.afterimage')
const ctrlBasePath = resolve(tmpDir, 'wide_target_control.afterimage')
const obsWall1Path = resolve(tmpDir, 'wall_obs1.json')
const obsWall2Path = resolve(tmpDir, 'wall_obs2.json')
const obsCtrl1Path = resolve(tmpDir, 'ctrl_obs1.json')

writeFileSync(wallBasePath, Buffer.from(await serialize(wallBaseWorld, new Map())))
writeFileSync(ctrlBasePath, Buffer.from(await serialize(controlBaseWorld, new Map())))
writeFileSync(obsWall1Path, JSON.stringify(obsWall1, null, 2))
writeFileSync(obsCtrl1Path, JSON.stringify(obsCtrl1, null, 2))

const wallAiworldOut = resolve(outDir, 'Active-probe-beyond-wall.aiworld')
const ctrlAiworldOut = resolve(outDir, 'Act-now-no-second-probe.aiworld')
const demoMp4Out = resolve(outDir, 'demo_v4_active_observation_60s.mp4')

// 3. Record ONE uninterrupted silent 1280x720 real-UI session covering BOTH workflows!
const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
})
const videoDir = resolve(tmpDir, 'raw_video')
mkdirSync(videoDir, { recursive: true })

let rawVideoPath = null
const pageErrors = []

try {
  const ctx = await browser.newContext({
    viewport: { width: 1280, height: 720 },
    acceptDownloads: true,
    recordVideo: { dir: videoDir, size: { width: 1280, height: 720 } },
  })
  const page = await ctx.newPage()
  page.on('pageerror', e => pageErrors.push(e.message))

  // Load the standalone offline v4 build directly
  await page.goto(pathToFileURL(v4Html).href + '#editor')
  await page.locator('#boot').waitFor({ state: 'hidden', timeout: 25000 })
  await page.waitForTimeout(800)

  // ================= PART A: Beyond-the-Wall Active Observation Rescue =================
  console.log('Part A: Importing Beyond-the-Wall base world (truth withheld)...')
  await page.setInputFiles('#picker', wallBasePath)
  await page.waitForFunction(() => Number(document.querySelector('#count')?.textContent || '0') >= 3, null, { timeout: 15000 })
  await page.waitForTimeout(1000)

  // Open Explore, enter goal, run initial exploration
  await page.click('#explore')
  await page.locator('#goalText').waitFor({ state: 'visible', timeout: 10000 })
  await page.fill('#goalText', wallGoal)
  await page.click('#runBatch')
  await page.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 1, null, { timeout: 25000 })
  await page.waitForTimeout(2000)
  await page.screenshot({ path: resolve(framesDir, '01_wall_initial_explore.png') })

  // Switch to Evidence tab and upload Clip 1 (short throw stopping before the wall)
  await page.click('[data-ft-tab="evidence"]')
  await page.waitForTimeout(600)
  await page.setInputFiles('#ftObsFile', obsWall1Path)
  await page.waitForTimeout(1500)

  // Click "Coverage & 2nd probe" -> reveals amber unobserved corridor + cyan 2nd probe preview!
  await page.click('#ftActiveProbeBtn')
  await page.locator('#ftRunSimProbe2Btn').waitFor({ state: 'visible', timeout: 20000 })
  await page.waitForTimeout(2800)
  await page.screenshot({ path: resolve(framesDir, '02_wall_unobserved_and_probe2.png') })

  // Read the UI's OWN recommended 2nd probe velocity from the panel (strictly no truth leak!)
  const probeLine = await page.locator('#ftPaneEvidence .ftCode').first().innerText()
  console.log('UI recommended 2nd probe line:', probeLine)
  const m = probeLine.match(/\[([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\]/)
  assert.ok(m, `Could not parse UI recommended probe velocity from "${probeLine}"`)
  const uiProbeVel = [Number(m[1]), Number(m[2]), Number(m[3])]

  // Execute the UI's own chosen probe through the isolated World B provider and upload Clip 2 via #ftObsFile!
  const obsWall2 = provWallB.observe(uiProbeVel, { durationSec: 1.8, sourceName: 'Clip 2 (planner 2nd probe)' })
  writeFileSync(obsWall2Path, JSON.stringify(obsWall2, null, 2))
  await page.setInputFiles('#ftObsFile', obsWall2Path)
  await page.waitForTimeout(1400)

  // Re-run Coverage & 2nd probe on Obs 1 + Obs 2 -> joint fit discovers localized downstream force!
  await page.click('#ftActiveProbeBtn')
  await page.locator('#ftApplyProbePlanBtn').waitFor({ state: 'visible', timeout: 20000 })
  await page.waitForTimeout(2400)
  await page.screenshot({ path: resolve(framesDir, '03_wall_joint_update_after_obs2.png') })

  // Commit verified revised plan as branch -> plays verified revised trajectory in 3D viewport!
  await page.click('#ftApplyProbePlanBtn')
  await page.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 2, null, { timeout: 25000 })
  await page.waitForTimeout(3500)
  await page.screenshot({ path: resolve(framesDir, '04_wall_verified_revised_branch.png') })

  // Save Active-probe-beyond-wall.aiworld directly from the real UI!
  await page.click('[data-ft-tab="branches"]')
  await page.waitForTimeout(1200)
  const [dlWall] = await Promise.all([
    page.waitForEvent('download'),
    page.click('#ftSaveBrBtn'),
  ])
  await dlWall.saveAs(wallAiworldOut)
  console.log('Saved real-UI .aiworld ->', wallAiworldOut)
  await page.waitForTimeout(1000)

  // ================= PART B: "Don't waste my time" Control (Act Now!) =================
  console.log('Part B: Importing Wide-Target-Control (shared robust action exists -> act_now)...')
  // Reload clean editor view before importing the second scene
  await page.goto('about:blank')
  await page.goto(pathToFileURL(v4Html).href + '#editor')
  await page.locator('#boot').waitFor({ state: 'hidden', timeout: 20000 })
  await page.waitForTimeout(600)

  await page.setInputFiles('#picker', ctrlBasePath)
  await page.waitForFunction(() => Number(document.querySelector('#count')?.textContent || '0') === 2, null, { timeout: 15000 })
  await page.waitForTimeout(900)

  await page.click('#explore')
  await page.locator('#goalText').waitFor({ state: 'visible', timeout: 10000 })
  await page.fill('#goalText', controlGoal)
  await page.click('#runBatch')
  await page.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 1, null, { timeout: 20000 })
  await page.waitForTimeout(1200)

  await page.click('[data-ft-tab="evidence"]')
  await page.waitForTimeout(500)
  await page.setInputFiles('#ftObsFile', obsCtrl1Path)
  await page.waitForTimeout(1200)

  // Click Coverage & 2nd probe -> immediately reports "Act now (no 2nd probe needed)"!
  await page.click('#ftActiveProbeBtn')
  await page.locator('#ftPaneEvidence:has-text("Act now (no 2nd probe needed)")').waitFor({ state: 'visible', timeout: 20000 })
  await page.waitForTimeout(2800)
  await page.screenshot({ path: resolve(framesDir, '05_control_act_now_no_second_probe.png') })

  await page.click('#ftApplyProbePlanBtn')
  await page.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 2, null, { timeout: 20000 })
  await page.waitForTimeout(2200)

  await page.click('[data-ft-tab="branches"]')
  await page.waitForTimeout(800)
  const [dlCtrl] = await Promise.all([
    page.waitForEvent('download'),
    page.click('#ftSaveBrBtn'),
  ])
  await dlCtrl.saveAs(ctrlAiworldOut)
  console.log('Saved control real-UI .aiworld ->', ctrlAiworldOut)
  await page.waitForTimeout(1000)

  rawVideoPath = await page.video().path()
  await ctx.close()
} finally {
  await browser.close()
}

assert.equal(pageErrors.length, 0, `UI had page errors: ${pageErrors.join('; ')}`)

// 4. Transcode raw WebM capture -> crisp silent H.264 MP4 (yuv420p) via FFmpeg
execFileSync('ffmpeg', [
  '-y', '-i', rawVideoPath,
  '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-preset', 'medium', '-an', '-movflags', '+faststart',
  demoMp4Out,
], { stdio: 'pipe' })
const durStr = execFileSync('ffprobe', [
  '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', demoMp4Out,
], { encoding: 'utf8' }).trim()
console.log(`Saved real-UI silent H.264 demo (${Number(durStr).toFixed(1)} s) -> ${demoMp4Out}`)

// 5. Independent Fresh-Tab Reopen Verification of BOTH .aiworld files + Withheld World B 3-Rate Check!
console.log('Verifying both saved .aiworld files in fresh Chromium tabs + withheld 120/240/480 Hz replay...')
const wallPkg = JSON.parse(readFileSync(wallAiworldOut, 'utf8'))
const ctrlPkg = JSON.parse(readFileSync(ctrlAiworldOut, 'utf8'))

const wallFut = wallPkg.world.context.extensions.futures
const ctrlFut = ctrlPkg.world.context.extensions.futures
assert.ok(wallFut.branches.length >= 2, 'Active-probe-beyond-wall.aiworld must have >= 2 branches')
assert.ok(wallFut.evidenceRecords.filter(e => e.kind === 'observation').length >= 2, 'Active-probe-beyond-wall.aiworld must persist both Obs 1 and Obs 2!')
assert.ok(ctrlFut.branches.length >= 2, 'Act-now-no-second-probe.aiworld must have >= 2 branches')
assert.equal(ctrlFut.evidenceRecords.filter(e => e.kind === 'observation').length, 1, 'Act-now control must persist ONLY 1 observation (no 2nd probe taken!)')

// Withheld true World B verification of the saved revised branch's launch!
const revisedBr = wallFut.branches.at(-1)
const prepTrueB = RapierFuturesBackend.prepareWorld(hiddenWorldB, 0, wallGoal)
const repTrueB = RapierFuturesBackend.replayCandidate(prepTrueB, revisedBr.actionSequence, revisedBr.durationSeconds)
const verTrueB = RapierFuturesBackend.verifyResult(prepTrueB, revisedBr.actionSequence, repTrueB, revisedBr.durationSeconds)
console.log(`Withheld true World B verification of saved revised branch "${revisedBr.label}": pass=${repTrueB.score.pass}, status=${verTrueB.status}, vel=${JSON.stringify(revisedBr.actionSequence[0].vel)}`)
assert.equal(repTrueB.score.pass, true, 'Saved revised branch MUST pass on withheld true World B!')
assert.equal(verTrueB.status, 'multi_rate_verified', 'Saved revised branch MUST be multi_rate_verified on withheld true World B!')

// Control true-world verification
const ctrlBr = ctrlFut.branches.at(-1)
const prepTrueC = RapierFuturesBackend.prepareWorld(controlBaseWorld, 0, controlGoal)
const repTrueC = RapierFuturesBackend.replayCandidate(prepTrueC, ctrlBr.actionSequence, ctrlBr.durationSeconds)
const verTrueC = RapierFuturesBackend.verifyResult(prepTrueC, ctrlBr.actionSequence, repTrueC, ctrlBr.durationSeconds)
console.log(`Withheld true Control verification of saved branch "${ctrlBr.label}": pass=${repTrueC.score.pass}, status=${verTrueC.status}`)
assert.equal(repTrueC.score.pass, true, 'Saved control branch MUST pass on true control world!')
assert.equal(verTrueC.status, 'multi_rate_verified', 'Saved control branch MUST be multi_rate_verified!')

// Fresh browser reopen check (zero page errors, zero replay mismatches!)
const br2 = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
try {
  for (const [label, filePath, expectedObs] of [
    ['Active-probe-beyond-wall', wallAiworldOut, 2],
    ['Act-now-no-second-probe', ctrlAiworldOut, 1],
  ]) {
    const p = await br2.newPage({ viewport: { width: 1280, height: 720 } })
    const errs = []
    p.on('pageerror', e => errs.push(e.message))
    await p.goto(pathToFileURL(v4Html).href + '#editor')
    await p.locator('#boot').waitFor({ state: 'hidden', timeout: 20000 })
    await p.setInputFiles('#picker', filePath)
    await p.waitForTimeout(1000)
    await p.click('#explore')
    await p.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 2, null, { timeout: 15000 })
    await p.click('[data-ft-tab="branches"]')
    await p.waitForTimeout(500)
    const brText = await p.locator('#ftPaneBranches').innerText()
    assert.equal(errs.length, 0, `${label} reopen had page errors: ${errs.join('; ')}`)
    assert.ok(!/Replay:\s*Mismatch/i.test(brText), `${label} reopen must have zero replay mismatches!`)
    console.log(`Fresh Chromium reopen verified [${label}]: 0 errors, 0 mismatches, obs=${expectedObs}`)
    await p.close()
  }
} finally {
  await br2.close()
}

// Clean up temporary raw inputs/webm so outputs_futures_v3 stays tidy
for (const f of [wallBasePath, ctrlBasePath, obsWall1Path, obsWall2Path, obsCtrl1Path, rawVideoPath]) {
  try { unlinkSync(f) } catch {}
}
console.log('ALL SECTION 4 REAL-UI DELIVERABLES GENERATED & INDEPENDENTLY VERIFIED!')
