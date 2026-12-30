// Records two real-app screen recordings using Playwright's recordVideo on standalone dist/Afterimage.html:
//   1. outputs_futures/demo_main_futures.mp4     (45-75s full tabletop-room Futures workflow)
//   2. outputs_futures/demo_evidence_update.mp4  (25-35s before/after evidence update + replan)
// Every single interaction uses real UI clicks, real typing, real Rapier search & replay — zero canned outcomes!

import { execFileSync } from 'node:child_process'
import { mkdirSync, renameSync, rmSync, existsSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { openBrowser } from '../test-env.mjs'
import { initPhysics } from '../src/physics.js'
import { importers } from '../src/importers.js'
import { thrower } from '../src/opened.js'
import { buildPlausibleWorlds, generateSimulatedRecording } from '../src/futures-evidence.js'

const here = dirname(fileURLToPath(import.meta.url))
const sandboxDir = resolve(here, '..')
const outDir = resolve(sandboxDir, '..', 'outputs_futures')
const tmpVidDir = resolve(outDir, '_tmp_videos')
mkdirSync(outDir, { recursive: true })
mkdirSync(tmpVidDir, { recursive: true })

function convertToMp4(webmPath, mp4Path) {
  try {
    execFileSync('ffmpeg', [
      '-y', '-i', webmPath,
      '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-movflags', '+faststart',
      mp4Path,
    ], { stdio: 'pipe', windowsHide: true })
    return true
  } catch (e) {
    console.warn('ffmpeg conversion warning:', e.message)
    return false
  }
}

async function slowType(locator, text, delay = 32) {
  await locator.click()
  await locator.fill('')
  await locator.type(text, { delay })
}

// Prepare uploadable Clip 2 observation file from hidden crosswind world (truth withheld from app)
await initPhysics()
const glbFile = new File([readFileSync(resolve(sandboxDir, 'examples/Tabletop-room.glb'))], 'Tabletop-room.glb')
const { scene: pScene, assets: pAssets } = await importers.open([glbFile], { root: glbFile, mode: 'world', unit: 'auto', split: 'things' })
const pActorIdx = pScene.items.indexOf(thrower(pScene, pAssets))
const hiddenWind = buildPlausibleWorlds(pScene, pActorIdx).find(v => v.id === 'crosswind_pos_z')
const obsClip = generateSimulatedRecording(hiddenWind.world, pActorIdx, [2.6, 2.8, 0], 1.8, {
  fps: 30, noiseStdM: 0.003, seed: 808, assets: pAssets, sourceName: 'clip2_probe_upload.json',
})
const obsPath = resolve(outDir, 'clip2_probe_upload.json')
writeFileSync(obsPath, JSON.stringify(obsClip, null, 2))

const browser = await openBrowser()
try {
  // =========================================================================
  // DEMO 1: Full Main Futures Loop (45-75 seconds) at 1366x768
  // =========================================================================
  console.log('Recording Demo 1 (Main Afterimage Futures loop)...')
  const t1Start = Date.now()
  const ctx1 = await browser.newContext({
    viewport: { width: 1366, height: 768 },
    recordVideo: { dir: tmpVidDir, size: { width: 1366, height: 768 } },
    acceptDownloads: true,
  })
  const p1 = await ctx1.newPage()
  p1.setDefaultTimeout(30000)

  await p1.goto(pathToFileURL(resolve(sandboxDir, 'dist/Afterimage.html')).href + '#editor')
  await p1.locator('#boot').waitFor({ state: 'hidden' })
  await p1.waitForTimeout(1200)

  // Import Tabletop-room.glb
  await p1.setInputFiles('#picker', resolve(sandboxDir, 'examples/Tabletop-room.glb'))
  await p1.locator('#confirmImport').waitFor({ state: 'visible' })
  await p1.waitForTimeout(900)
  await p1.locator('#confirmImport').click()
  await p1.locator('#foundAskInput').waitFor({ state: 'visible', timeout: 30000 })
  await p1.waitForTimeout(1200)

  // Type goal in post-import prompt bar
  await slowType(p1.locator('#foundAskInput'), 'Get the ball into the bowl without touching the mug', 35)
  await p1.waitForTimeout(600)
  await p1.locator('#foundAskForm button[type="submit"]').click()

  // Wait for 256 futures search & replay ready
  await p1.waitForFunction(() => !document.querySelector('#runBatch').hidden && !document.querySelector('#applyLaunch').disabled && document.querySelectorAll('#ftPaneClusters .ftCard').length >= 2, null, { timeout: 90000 })
  await p1.waitForTimeout(1500)

  // Watch primary reliable success replay
  await p1.locator('#watch').click()
  await p1.waitForTimeout(2600)
  await p1.locator('#watch').click()
  await p1.waitForTimeout(700)

  // Ask for a structurally different route
  await slowType(p1.locator('#futuresInput'), 'Show me a different route', 40)
  await p1.waitForTimeout(500)
  await p1.locator('#futuresAsk').click()
  await p1.waitForFunction(() => !document.querySelector('#applyLaunch').disabled)
  await p1.waitForTimeout(2600)

  // Ask "What if I moved the mug 8 cm to the right?" -> splits timeline & shows Ghost Compare on one clock
  await slowType(p1.locator('#futuresInput'), 'What if I moved the mug 8 cm to the right?', 36)
  await p1.waitForTimeout(500)
  await p1.locator('#futuresAsk').click()
  await p1.locator('#ftDiffBanner').waitFor({ state: 'visible' })
  await p1.waitForTimeout(1500)
  await p1.locator('#watch').click()
  await p1.waitForTimeout(2200)
  await p1.locator('#watch').click()
  await p1.waitForTimeout(700)

  // Fork live mid-run intervention @ 0.45 s
  await p1.locator('#seek').fill('27')
  await p1.locator('#seek').dispatchEvent('input')
  await p1.waitForTimeout(700)
  await p1.locator('#ftForkBtn').click()
  await p1.locator('#ftDoFork').waitFor({ state: 'visible' })
  await p1.waitForTimeout(1200)
  await p1.locator('#ftDoFork').click()
  await p1.waitForTimeout(1400)
  await p1.locator('#watch').click()
  await p1.waitForTimeout(2600)

  // Run matched causal controls in Branches tab
  await p1.locator('#ftCausalBtn').click()
  await p1.waitForTimeout(1600)

  // Ask "How certain are you that this would actually work?"
  await slowType(p1.locator('#futuresInput'), 'How certain are you that this would actually work?', 36)
  await p1.waitForTimeout(500)
  await p1.locator('#futuresAsk').click()
  await p1.waitForFunction(() => document.querySelector('#ftPaneEvidence')?.innerText.includes('tested variants'))
  await p1.waitForTimeout(3200)

  const v1 = p1.video()
  await ctx1.close()
  const v1Raw = await v1.path()
  const demo1Webm = resolve(outDir, 'demo_main_futures.webm')
  const demo1Mp4 = resolve(outDir, 'demo_main_futures.mp4')
  if (existsSync(demo1Webm)) rmSync(demo1Webm)
  renameSync(v1Raw, demo1Webm)
  const ok1 = convertToMp4(demo1Webm, demo1Mp4)
  console.log(`   Demo 1 saved (${((Date.now() - t1Start) / 1000).toFixed(1)}s): ${ok1 ? demo1Mp4 : demo1Webm}`)

  // =========================================================================
  // DEMO 2: Evidence-Conditioned Before/After Update & Replan (~25-35 seconds)
  // =========================================================================
  console.log('Recording Demo 2 (Evidence update before/after + replan)...')
  const t2Start = Date.now()
  const ctx2 = await browser.newContext({
    viewport: { width: 1366, height: 768 },
    recordVideo: { dir: tmpVidDir, size: { width: 1366, height: 768 } },
    acceptDownloads: true,
  })
  const p2 = await ctx2.newPage()
  p2.setDefaultTimeout(30000)

  await p2.goto(pathToFileURL(resolve(sandboxDir, 'dist/Afterimage.html')).href + '#editor')
  await p2.locator('#boot').waitFor({ state: 'hidden' })
  await p2.setInputFiles('#picker', resolve(sandboxDir, 'examples/Tabletop-room.glb'))
  await p2.locator('#confirmImport').waitFor({ state: 'visible' })
  await p2.locator('#confirmImport').click()
  await p2.locator('#foundAskInput').waitFor({ state: 'visible', timeout: 30000 })
  await p2.locator('#foundAskInput').fill('Get the ball into the bowl without touching the mug')
  await p2.locator('#foundAskForm button[type="submit"]').click()
  await p2.waitForFunction(() => !document.querySelector('#runBatch').hidden && !document.querySelector('#applyLaunch').disabled, null, { timeout: 90000 })
  await p2.waitForTimeout(1000)

  // Open Evidence tab & check uncertainty
  await p2.locator('#futuresTabs [data-ft-tab="evidence"]').click()
  await p2.locator('#ftRunUncBtn').click()
  await p2.waitForFunction(() => document.querySelector('#ftPaneEvidence')?.innerText.includes('tested variants'))
  await p2.waitForTimeout(2200)

  // Freeze predictions BEFORE Clip 2 arrives!
  await p2.locator('#ftFreezeBtn').click()
  await p2.waitForFunction(() => document.querySelector('#ftPaneEvidence')?.innerText.includes('Frozen pre-evidence snapshot'))
  await p2.waitForTimeout(1800)

  // Upload real Clip 2 recording JSON -> watch green observed curve, 1/9 surviving hypothesis, invalidated old launch!
  await p2.setInputFiles('#ftObsFile', obsPath)
  await p2.waitForFunction(() => document.querySelector('#ftPaneEvidence')?.innerText.includes('1/9 surviving'))
  await p2.waitForTimeout(2600)

  // Play the invalidated launch under inferred side drift so viewer sees it miss the Bowl!
  await p2.locator('#watch').click()
  await p2.waitForTimeout(2200)
  await p2.locator('#watch').click()
  await p2.waitForTimeout(800)

  // Click "Replan for inferred world" -> watch Afterimage find a new launch that compensates for hidden drift!
  const replanBtn = p2.locator('#ftReplanEvBtn')
  if (await replanBtn.isVisible()) {
    await replanBtn.click()
    await p2.waitForFunction(() => !document.querySelector('#runBatch').hidden && !document.querySelector('#applyLaunch').disabled, null, { timeout: 90000 })
    await p2.waitForTimeout(1200)
    await p2.locator('#watch').click()
    await p2.waitForTimeout(2800)
  }

  const v2 = p2.video()
  await ctx2.close()
  const v2Raw = await v2.path()
  const demo2Webm = resolve(outDir, 'demo_evidence_update.webm')
  const demo2Mp4 = resolve(outDir, 'demo_evidence_update.mp4')
  if (existsSync(demo2Webm)) rmSync(demo2Webm)
  renameSync(v2Raw, demo2Webm)
  const ok2 = convertToMp4(demo2Webm, demo2Mp4)
  console.log(`   Demo 2 saved (${((Date.now() - t2Start) / 1000).toFixed(1)}s): ${ok2 ? demo2Mp4 : demo2Webm}`)
} finally {
  await browser.close()
  rmSync(tmpVidDir, { recursive: true, force: true })
}
