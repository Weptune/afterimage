// Browser end-to-end test for:
//   1. Standalone controlled hidden-tether demo (/#hidden + /api/hidden 403 guard).
//   2. Real Native MuJoCo workflow on Sorter.xml: disabled-by-default Fit/Check, malformed recording
//      rejection, actual recording export & file-picker reload, non-destructive fit preview,
//      branch isolation & switching, portable calibrated .aiworld save/reopen replay verification,
//      Clip 1 -> Clip 2 stable-ID comparison with 3rd-clip disable, and exact native Plan risk verdict.
import assert from 'node:assert/strict'
import {mkdirSync,readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {spawnSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {openBrowser,out,python,startServer} from './test-env.mjs'

// Policy files and recorded runs, checked in Python without a browser.
const files=spawnSync(python,['-B','-m','hidden.test_policy_files'],
  {cwd:fileURLToPath(new URL('mujoco_native',import.meta.url)),encoding:'utf8',timeout:180000,windowsHide:true})
assert.equal(files.status,0,files.stderr)

const evidenceDir=resolve(process.env.AFTERIMAGE_EVIDENCE_DIR || out('hidden'))
mkdirSync(evidenceDir,{recursive:true})

const {server,url}=await startServer({port:process.env.HIDDEN_TEST_PORT})

const browser=await openBrowser()
try{
  const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true})
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.setDefaultTimeout(60000)

  // --- PART 1: Standalone controlled hidden-tether example (/#hidden) ---
  await page.goto(url+'/#hidden')
  await page.waitForFunction(()=>!document.querySelector('#hidRunTest').disabled)
  assert.equal((await page.locator('#hidPanel h2').textContent()).trim(),'What could be hidden here?')
  assert.match(await page.locator('#hidTwinBadge').textContent(),/0\.000 m/)
  assert((await page.locator('#hidList .hidItem').count())>=4)
  assert.match(await page.locator('#hidPlanCard').textContent(),/Not sure · test first/)
  await page.waitForTimeout(400)
  await page.screenshot({path:resolve(evidenceDir,'editor_hidden_before.png')})

  await page.locator('#hidRunTest').click()
  await page.waitForFunction(()=>document.querySelectorAll('#hidList .hidItem.ruled-out').length>=3)
  assert.match(await page.locator('#hidList .hidItem').first().locator('.hidLabel').textContent(),/Hidden elastic tether/i)
  assert(parseFloat(await page.locator('#hidList .hidItem').first().locator('.hidProb').textContent())>=90)
  assert.match(await page.locator('#hidPlanCard').textContent(),/Goal met/)
  await page.waitForTimeout(450)
  await page.screenshot({path:resolve(evidenceDir,'editor_hidden_after.png')})

  await page.locator('#hidVarFree').click()
  await page.waitForFunction(()=>!document.querySelector('#hidRunTest').disabled&&document.querySelectorAll('#hidList .hidItem.ruled-out').length===0)
  await page.locator('#hidRunTest').click()
  await page.waitForFunction(()=>document.querySelectorAll('#hidList .hidItem.ruled-out').length>=3)
  assert.match(await page.locator('#hidList .hidItem').first().locator('.hidLabel').textContent(),/Nothing hidden/i)
  assert.match(await page.locator('#hidPlanCard').textContent(),/Goal met/)

  await page.locator('#hidExit').click()
  await page.waitForFunction(()=>!document.body.classList.contains('hidden-mode'))

  // --- PART 2: Real Native MuJoCo workflow on Sorter.xml ---
  await page.locator('#import').click()
  await page.locator('#mjExample').click()
  await page.waitForFunction(()=>document.body.classList.contains('native'))

  // 2a. Fit preview & Check hidden MUST start disabled when no recording is loaded!
  assert.equal(await page.locator('#mjFitBtn').isDisabled(),true)
  assert.equal(await page.locator('#mjHiddenBtn').isDisabled(),true)
  assert.equal(await page.locator('#mjApplyFitBtn').isDisabled(),true)
  assert.equal(await page.locator('#mjLoadClip2Btn').isDisabled(),true)

  // 2b. Simulate 0.2 s on Original branch with a scheduled command change, then export lossless v2 recording JSON!
  await page.locator('#mjDuration').fill('0.2')
  await page.locator('#mjScheduleBox summary').click()
  await page.locator('#mjSchedule').fill('[{"tick":5,"values":[0.2,-0.1,0.1,0.0]}]')
  await page.locator('#mjRun').click()
  await page.waitForFunction(()=>Number(document.querySelector('#mjSeek').max)>=5)
  const origFramesMax=Number(await page.locator('#mjSeek').getAttribute('max'))
  assert(origFramesMax>=5,'Expected simulated frames on original branch, got '+origFramesMax)

  const recDlPromise=page.waitForEvent('download')
  await page.locator('#mjExportRec').click()
  const recDl=await recDlPromise
  const savedRecBytes=readFileSync(await recDl.path())
  const savedRecJson=JSON.parse(savedRecBytes.toString('utf8'))
  assert.equal(savedRecJson.format,'afterimage-mujoco-recording')
  assert.equal(savedRecJson.version,2)
  assert.equal(savedRecJson.control_encoding,'dense')
  assert.equal(savedRecJson.source,'native_export')
  assert.equal(savedRecJson.ticks.length,18)
  assert.equal(savedRecJson.ctrl.length,savedRecJson.ticks.at(-1))
  assert(savedRecJson.controller_recipe,'Exported v2 recording should retain controller_recipe provenance')

  // 2c. Reject malformed recording input visibly and keep Fit/Check disabled!
  await page.locator('#mjRecFile').setInputFiles({
    name:'bad.json',mimeType:'application/json',buffer:Buffer.from('{"format":"wrong","ticks":[]}')
  })
  await page.waitForFunction(()=>document.querySelector('#mjStatus').textContent.includes('Invalid recording JSON'))
  assert.match(await page.locator('#mjStatus').textContent(),/Invalid recording JSON/)
  assert.equal(await page.locator('#mjFitBtn').isDisabled(),true)
  assert.equal(await page.locator('#mjHiddenBtn').isDisabled(),true)

  // 2d. Load the real saved recording JSON via file picker -> verify source badge & enable Fit/Check!
  await page.locator('#mjRecFile').setInputFiles({
    name:'sorter-rec.json',mimeType:'application/json',buffer:savedRecBytes
  })
  await page.waitForFunction(()=>document.querySelector('#mjRecSource').textContent.includes('native_export'))
  assert.match(await page.locator('#mjRecSource').textContent(),/native_export/)
  assert.equal(await page.locator('#mjFitBtn').isDisabled(),false)
  assert.equal(await page.locator('#mjHiddenBtn').isDisabled(),false)

  // 2e. Check hidden on Clip 1 -> verify stable IDs, informative tracked body, then load Clip 2 -> 3rd clip disabled!
  await page.locator('#mjHiddenBtn').click()
  await page.waitForFunction(()=>document.querySelectorAll('#mjHiddenList .mjHyp').length>=2&&!document.querySelector('#mjLoadClip2Btn').disabled)
  const preIds=await page.locator('#mjHiddenList .mjHyp').evaluateAll(els=>els.map(e=>e.dataset.id))
  assert(preIds.includes('h_clean'),'Expected stable clean hypothesis ID h_clean')

  // Upload the same exported recording as an uninformative Clip 2 -> must preserve stable IDs and disable 3rd clip!
  await page.locator('#mjRecFile2').setInputFiles({
    name:'sorter-clip2.json',mimeType:'application/json',buffer:savedRecBytes
  })
  await page.waitForFunction(()=>document.querySelector('#mjLoadClip2Btn').disabled&&document.querySelector('#mjHiddenRung').textContent.includes('2 clips'))
  const postIds=await page.locator('#mjHiddenList .mjHyp').evaluateAll(els=>els.map(e=>e.dataset.id))
  assert.deepEqual(postIds,preIds,'Hypothesis IDs must remain stable across Clip 1 and Clip 2 comparison')
  assert.equal(await page.locator('#mjLoadClip2Btn').isDisabled(),true,'3rd clip must be disabled after 2 clips')

  // 2e-ii. Switching Tracked body after Clip 2 MUST keep 2 clips, preserve IDs, and keep Load Clip 2 disabled!
  const trackOpts=await page.locator('#mjTrackBody option').evaluateAll(els=>els.map(e=>e.value))
  const curTrack=await page.locator('#mjTrackBody').inputValue()
  const nextTrack=trackOpts.find(v=>v!==curTrack)
  assert(nextTrack,'Expected multiple bodies in Tracked body dropdown')
  await page.locator('#mjTrackBody').selectOption(nextTrack)
  await page.waitForFunction(v=>document.querySelector('#mjTrackBody').value===v&&document.querySelector('#mjHiddenRung').textContent.includes('2 clips'),nextTrack)
  const retrackIds=await page.locator('#mjHiddenList .mjHyp').evaluateAll(els=>els.map(e=>e.dataset.id))
  assert.deepEqual(retrackIds,postIds,'Retracking must preserve Clip 2 hypothesis IDs')
  assert.equal(await page.locator('#mjLoadClip2Btn').isDisabled(),true,'Retracking must NOT re-enable Load Clip 2 after 2 clips')

  // 2f. Exact native Plan risk check with active 2-clip evidence -> must evaluate >1 hypotheses and FAIL native replay on 0.2s hold!
  await page.locator('#mjConfBtn').click()
  await page.waitForFunction(()=>!document.querySelector('#mjConfBtn').disabled&&!document.querySelector('#mjConfidence').hidden)
  const confText=await page.locator('#mjConfidence').textContent()
  assert.match(confText,/Edited controls · Native replay: FAIL/,'Default short hold cannot knock over orange parcel; risk MUST report Native replay: FAIL, got: '+confText)
  assert(!confText.includes('nominal_only'),'With active checked evidence, Plan risk should use that evidence, got: '+confText)

  // 2f-ii. Loading a replacement Clip 1 WITHOUT running Check hidden MUST clear prior evidence so Plan risk runs nominal_only (1/1)!
  await page.locator('#mjRecFile').setInputFiles({
    name:'sorter-replacement-clip1.json',mimeType:'application/json',buffer:savedRecBytes
  })
  await page.waitForFunction(()=>document.querySelector('#mjConfidence').hidden&&document.querySelectorAll('#mjHiddenList .mjHyp').length===0)
  await page.locator('#mjConfBtn').click()
  await page.waitForFunction(()=>!document.querySelector('#mjConfBtn').disabled&&!document.querySelector('#mjConfidence').hidden)
  const confNomText=await page.locator('#mjConfidence').textContent()
  assert.match(confNomText,/nominal_only/,'After loading replacement Clip 1 without checking it, Plan risk MUST fall back to nominal_only, got: '+confNomText)
  assert.match(confNomText,/0\/1 alternatives pass/,'Nominal-only Plan risk must evaluate exactly 1 nominal model, got: '+confNomText)

  // 2g. Non-destructive Fit preview + chained 2-step calibration + Original branch preserved + Calibrated .aiworld save & reopen!
  await page.locator('#mjDemoBox summary').click()
  await page.locator('#mjDemoShift').click()
  await page.waitForFunction(()=>document.querySelector('#mjRecSource').textContent.includes('synthetic_demo_shift'))
  await page.locator('#mjFitBtn').click()
  await page.waitForFunction(()=>!document.querySelector('#mjFitInfo').hidden&&!document.querySelector('#mjApplyFitBtn').disabled)
  // Original timeline MUST still be untouched during Fit preview!
  assert.equal(Number(await page.locator('#mjSeek').getAttribute('max')),origFramesMax,'Fit preview must NOT clear original timeline')
  await page.screenshot({path:resolve(evidenceDir,'editor_mujoco_hidden.png')})

  // Apply Fit 1 -> branch 2, then chain Fit 2 -> branch 3, simulate on chained calibrated branch, save .aiworld!
  await page.locator('#mjApplyFitBtn').click()
  await page.waitForFunction(()=>document.querySelectorAll('#mjBranch option').length===2)
  await page.locator('#mjDemoShift').click()
  await page.waitForFunction(()=>document.querySelector('#mjRecSource').textContent.includes('synthetic_demo_shift'))
  await page.locator('#mjFitBtn').click()
  await page.waitForFunction(()=>!document.querySelector('#mjFitInfo').hidden&&!document.querySelector('#mjApplyFitBtn').disabled)
  await page.locator('#mjApplyFitBtn').click()
  await page.waitForFunction(()=>document.querySelectorAll('#mjBranch option').length===3)
  await page.locator('#mjDuration').fill('0.15')
  await page.locator('#mjRun').click()
  await page.waitForFunction(()=>Number(document.querySelector('#mjSeek').max)>=4)

  const worldDlPromise=page.waitForEvent('download')
  await page.locator('#mjSave').click()
  const worldDl=await worldDlPromise
  const savedWorldBytes=readFileSync(await worldDl.path())
  const savedWorldJson=JSON.parse(savedWorldBytes.toString('utf8'))
  const savedCal=savedWorldJson.world.context.extensions['mujoco.native'].calibration
  assert(savedCal&&Array.isArray(savedCal.mass_scales_exact),'Saved .aiworld must include exact calibration provenance')
  assert.equal(savedCal.chain?.length,2,'Chained 2-step calibration must record chain provenance of length 2')

  // Switch back to original branch -> original timeline frames MUST be restored!
  await page.locator('#mjBranch').selectOption('original')
  await page.waitForFunction(n=>Number(document.querySelector('#mjSeek').max)===n,origFramesMax)

  // Close Native MuJoCo, reopen the saved calibrated .aiworld -> Replay verified!
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))
  await page.locator('#picker').setInputFiles({
    name:'calibrated.aiworld',mimeType:'application/json',buffer:savedWorldBytes
  })
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjCheck').textContent.includes('Replay verified'))
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))

  // --- PART 2H: Interactive Counterfactual Controller Audit (Sweep arm / Sorter.xml contact goal + save/reopen + legacy replay-only) ---
  await page.locator('#import').click()
  await page.locator('#mjExample').click()
  await page.waitForFunction(()=>document.body.classList.contains('native'))
  // Run verified PD policy (values=[1.4, 0, 0, 0], kp=42, kd=9, 2.4s) against default contact goal ("Knock over orange parcel without touching blue parcel")
  await page.locator('#mjMode').selectOption('pd')
  await page.locator('#mjKp').fill('42')
  await page.locator('#mjKd').fill('9')
  await page.locator('#mjDuration').fill('2.4')
  const actNums=page.locator('#mjControls input[type=number]')
  await actNums.nth(0).fill('1.4')
  await actNums.nth(1).fill('0')
  await actNums.nth(2).fill('0')
  await actNums.nth(3).fill('0')
  await page.locator('#mjRun').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditRun').disabled&&document.querySelector('#mjAuditPolicy').textContent.includes('Verified PD policy'))
  const auditOrigMax=Number(await page.locator('#mjSeek').getAttribute('max'))

  // Select Orange parcel (body 5), set 1.50x mass scale, run synchronized 3-way counterfactual audit!
  await page.locator('#mjAuditBody').selectOption('5')
  await page.locator('#mjAuditBox .auditPresets button[data-scale="1.5"]').click()
  assert.match(await page.locator('#mjAuditMassReadout').textContent(),/0\.42 kg/,'Applied mass readout should show 0.28 -> 0.42 kg')
  await page.locator('#mjAuditRun').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditDock').hidden&&document.querySelectorAll('#mjAuditCards .auditCard').length===3)
  const cardOrig=await page.locator('#mjAuditCards .auditCard[data-run="original"]').textContent()
  const cardFixed=await page.locator('#mjAuditCards .auditCard[data-run="fixed_replay"]').textContent()
  const cardReact=await page.locator('#mjAuditCards .auditCard[data-run="reactive"]').textContent()
  assert.match(cardOrig,/PASS/,'Original 1.0x Sorter contact goal should PASS, got: '+cardOrig)
  assert.match(cardFixed,/FAIL/,'Fixed replay at 1.5x orange parcel mass should FAIL, got: '+cardFixed)
  assert.match(cardReact,/PASS/,'Reactive PD at 1.5x orange parcel mass should PASS, got: '+cardReact)
  assert.match(cardOrig,/Replay ✓/)
  assert.match(cardFixed,/Replay ✓/)
  assert.match(cardReact,/Replay ✓/)
  const divText=await page.locator('#mjAuditDivergence').textContent()
  assert.match(divText,/tick 348/,'Expected parcel-contact reaction at tick 348, got: '+divText)
  assert.match(divText,/tick 349/,'Expected trajectory divergence at tick 349, got: '+divText)
  assert.match(divText,/PD drives saturated/,'Should report PD-motor saturation separately from resting direct channel')
  assert.equal(await page.locator('#mjAuditPlot svg').count(),1,'Expected wide inline SVG state+command divergence plot')
  const plotSvgTxt=await page.locator('#mjAuditPlot svg').textContent()
  assert.match(plotSvgTxt,/Orange parcel tilt/,'Plot should show Orange parcel tilt, got: '+plotSvgTxt)
  assert.match(plotSvgTxt,/goal 60 deg/,'Plot should show 60 deg goal line, got: '+plotSvgTxt)

  // Switch active synchronized playback view to Fixed replay, then back to Reactive, and capture showcase screenshot!
  await page.locator('#mjAuditCards .auditCard[data-run="fixed_replay"]').click()
  assert.match(await page.locator('#mjBadge').textContent(),/Fixed replay/)
  await page.locator('#mjAuditCards .auditCard[data-run="reactive"]').click()
  assert.match(await page.locator('#mjBadge').textContent(),/Full feedback|Reactive/)
  await page.waitForTimeout(350)
  await page.screenshot({path:resolve(evidenceDir,'editor_counterfactual_audit.png')})

  // Run Mass sweep (renamed from Breaking point) -> verify 4 regimes, non-monotonic notice, and 3.50x / 5.00x rows!
  await page.locator('#mjAuditSweep').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditPaneSweep').hidden&&document.querySelectorAll('#mjAuditSweepOut tbody tr').length>=11)
  const sweepTxt=await page.locator('#mjAuditPaneSweep').textContent()
  assert.match(sweepTxt,/Non-monotonic/,'Sorter sweep should warn about non-monotonic pass/fail regions')
  assert.match(sweepTxt,/3\.50×/,'Sweep must expose 3.50x mass scale')
  assert.match(sweepTxt,/5\.00×/,'Sweep must expose 5.00x mass scale')

  // Run Check stability (1x / 2x / 4x substeps at frozen control rate) -> Sorter 1.5x MUST report SENSITIVE!
  await page.locator('#mjAuditDockStab').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditPaneStab').hidden&&document.querySelector('#mjAuditStabBadge').textContent.includes('SENSITIVE'))
  const stabTxt=await page.locator('#mjAuditStabOut').textContent()
  assert.match(stabTxt,/500 Hz.*1000 Hz.*2000 Hz/s,'Stability table must list 500, 1000, and 2000 Hz')
  assert.match(stabTxt,/Unmodified baseline/,'Stability warning must flag that unmodified baseline changes with frequency')
  await page.waitForTimeout(250)
  await page.screenshot({path:resolve(evidenceDir,'editor_counterfactual_stability.png')})

  // Export audit JSON -> MUST include matching comparison + stability + warnings with matching audit_identity!
  const expJsonDlP=page.waitForEvent('download')
  await page.locator('#mjAuditExport').click()
  const expJsonObj=JSON.parse(readFileSync(await (await expJsonDlP).path(),'utf8'))
  assert.equal(expJsonObj.export_scope,'comparison_and_stability','Export after stability check must include stability')
  assert.equal(expJsonObj.stability?.audit_identity?.key,expJsonObj.audit_identity?.key,'Exported comparison and stability identities must match')
  assert.ok(Array.isArray(expJsonObj.stability_warnings)&&expJsonObj.stability_warnings.length>0,'Exported stability warnings must be preserved')

  // Scale-mismatch regression: change sidebar preset to 5.0x then click Dock Check stability -> header, comparison AND stability MUST all update to 5.00x!
  await page.locator('#mjAuditBox .auditPresets button[data-scale="5.0"]').click()
  assert.match(await page.locator('#mjAuditDockSub').textContent(),/1\.50×.*5\.00×/,'Header should warn that sidebar was edited to 5.00x before re-run')
  await page.locator('#mjAuditDockStab').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditDockSub').textContent.includes('5.00×')&&!document.querySelector('#mjAuditDockSub').textContent.includes('edited')&&!document.querySelector('#mjAuditPaneStab').hidden)
  assert.match(await page.locator('#mjBadge').textContent(),/5\.00×/,'3D timeline must stay synchronized at 5.00x')
  // Restore 1.50x comparison for .aiworld save/reopen assertions below (and verify comparison_only export label!)
  await page.locator('#mjAuditBox .auditPresets button[data-scale="1.5"]').click()
  await page.locator('#mjAuditRun').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditDockSub').textContent.includes('1.50×')&&!document.querySelector('#mjAuditPaneCompare').hidden)
  const expOnlyDlP=page.waitForEvent('download')
  await page.locator('#mjAuditExport').click()
  const expOnlyObj=JSON.parse(readFileSync(await (await expOnlyDlP).path(),'utf8'))
  assert.equal(expOnlyObj.export_scope,'comparison_only','Export before stability check must be explicitly labeled comparison_only')
  assert.equal(expOnlyObj.stability,null,'Comparison-only export must not attach stale stability from another scale')

  // Save .aiworld while audit view is active -> verify original policy + audit provenance saved AND reopen restores both!
  const auditWorldDlP=page.waitForEvent('download')
  await page.locator('#mjSave').click()
  const auditWorldDl=await auditWorldDlP
  const auditWorldBytes=readFileSync(await auditWorldDl.path())
  const auditWorldJson=JSON.parse(auditWorldBytes.toString('utf8'))
  const mjExt=auditWorldJson.world.context.extensions['mujoco.native']
  assert.equal(mjExt.controller_recipe?.mode,'pd','Saved .aiworld must preserve original PD controller_recipe separately from ctrl log')
  assert.equal(mjExt.policy_provenance?.verified,true,'Saved .aiworld must preserve verified policy_provenance')
  assert.equal(mjExt.audit?.intervention?.scale,1.5,'Saved .aiworld must preserve counterfactual audit intervention')

  // Exit audit view -> untouched original timeline restored!
  await page.locator('#mjAuditExit').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditDock').hidden)
  assert.equal(Number(await page.locator('#mjSeek').getAttribute('max')),auditOrigMax,'Exiting audit view must restore untouched original timeline')

  // Close & reopen saved audit .aiworld -> Replay verified + Verified PD policy + audit automatically restored!
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))
  await page.locator('#picker').setInputFiles({
    name:'audit-reopen.aiworld',mimeType:'application/json',buffer:auditWorldBytes
  })
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjCheck').textContent.includes('Replay verified')&&!document.querySelector('#mjAuditDock').hidden)
  assert.match(await page.locator('#mjAuditPolicy').textContent(),/Verified PD policy/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="reactive"]').textContent(),/PASS/)

  // Nonaligned branch UI test: step 1 tick (unaligned tick 1!), simulate 0.4 s from tick 1, save .aiworld, reopen -> policy restored & Exit returns to exact absolute tick!
  await page.locator('#mjReset').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditDock').hidden&&Number(document.querySelector('#mjSeek').max)===0)
  await page.locator('#mjStep').click()
  await page.waitForFunction(()=>document.querySelector('#mjBadge').textContent.includes('Step 1 '))
  await page.locator('#mjDuration').fill('0.4')
  await page.locator('#mjRun').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditPolicy').textContent.includes('steps 1–201'))
  await page.locator('#mjAuditBody').selectOption('5')
  // Test sidebar Check stability BEFORE any first comparison on this fresh unaligned branch!
  await page.locator('#mjAuditStabBtn').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditDock').hidden&&!document.querySelector('#mjAuditPaneStab').hidden&&!document.querySelector('#mjAuditStabBadge').textContent.includes('not checked'))
  assert.match(await page.locator('#mjAuditDockSub').textContent(),/1\.50×/,'Sidebar stability before first comparison must compute and bind matching comparison')
  const unalignedDlP=page.waitForEvent('download')
  await page.locator('#mjSave').click()
  const unalignedBytes=readFileSync(await (await unalignedDlP).path())
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))
  await page.locator('#picker').setInputFiles({
    name:'unaligned-branch.aiworld',mimeType:'application/json',buffer:unalignedBytes
  })
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjCheck').textContent.includes('Replay verified')&&!document.querySelector('#mjAuditDock').hidden)
  assert.match(await page.locator('#mjAuditPolicy').textContent(),/Verified PD policy.*steps 1–201/)
  await page.locator('#mjAuditExit').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditDock').hidden)
  assert.match(await page.locator('#mjBadge').textContent(),/Step 201 /,'Exiting unaligned branch audit must return to absolute tick 201')

  // Legacy replay-only .aiworld (no controller_recipe / policy_provenance) -> Replay verified, clear Replay-only message, Audit button disabled!
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))
  const legacyWorld=JSON.parse(auditWorldBytes.toString('utf8'))
  delete legacyWorld.world.context.extensions['mujoco.native'].controller_recipe
  delete legacyWorld.world.context.extensions['mujoco.native'].policy_provenance
  delete legacyWorld.world.context.extensions['mujoco.native'].audit
  await page.locator('#picker').setInputFiles({
    name:'legacy-replay-only.aiworld',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(legacyWorld))
  })
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjCheck').textContent.includes('Replay verified'))
  assert.match(await page.locator('#mjAuditPolicy').textContent(),/Replay only/)
  assert.equal(await page.locator('#mjAuditRun').isDisabled(),true,'Audit button must stay disabled when original controller recipe is unavailable')
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))

  // --- PART 2I: Frozen Pretrained Neural Agent (HalfCheetah-v3 SAC, MIT) End-to-End ---
  await page.locator('#import').click()
  await page.locator('#mjAgentExample').click()
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjMode').value==='learned')
  assert.match(await page.locator('#mjLearnedMeta').textContent(),/HalfCheetah|MLP 17.*20 Hz.*SHA-256/)
  await page.locator('#mjRun').click()
  await page.waitForFunction(()=>document.querySelector('#mjCheck').textContent.includes('Replay verified')&&document.querySelector('#mjAuditPolicy').textContent.includes('Verified frozen AI policy'))
  assert.match(await page.locator('#mjAuditPolicy').textContent(),/live captured/)
  await page.locator('#mjAuditBody').selectOption('1')
  await page.locator('#mjAuditBox .auditPresets button[data-scale="1.5"]').click()
  await page.locator('#mjAuditRun').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditDock').hidden&&document.querySelector('#mjAuditDockSub').textContent.includes('1.50×'))
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="original"]').textContent(),/PASS/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="fixed_replay"]').textContent(),/FAIL/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="reactive"]').textContent(),/PASS/)
  const agDiv=await page.locator('#mjAuditDivergence').textContent()
  assert.match(agDiv,/tick 5/,'HalfCheetah SAC must observe & react at tick 5 (50 ms)')
  assert.match(agDiv,/tick 6/,'HalfCheetah trajectories must diverge at tick 6 (60 ms)')
  assert.match(await page.locator('#mjAuditPlot svg').textContent(),/torso \+X disp/)
  await page.waitForTimeout(300)
  await page.screenshot({path:resolve(evidenceDir,'editor_learned_agent_audit.png')})

  // Numerical stability at frozen 20 Hz control period across 100 / 200 / 400 Hz physics -> STABLE (3/3)!
  await page.locator('#mjAuditDockStab').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditPaneStab').hidden&&document.querySelector('#mjAuditStabBadge').textContent.includes('STABLE (3/3)'))
  assert.match(await page.locator('#mjAuditStabOut').textContent(),/100 Hz.*200 Hz.*400 Hz/s)
  await page.locator('#mjAuditTabCompare').click()

  // Editing mass and checking stability must keep the chosen delay, including in the export.
  const hoPreset=page.locator('#mjAuditHandoverBar button[data-ho-ms="750"]')
  const hoCard=page.locator('#mjAuditCards [data-run="handover"]')
  await hoPreset.click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditCards [data-run="handover"]')?.textContent.includes('750 ms'))
  await page.locator('#mjAuditScaleNum').fill('2.0')
  await page.locator('#mjAuditDockStab').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditPaneStab').hidden)
  assert.match(await page.locator('#mjAuditStabOut').textContent(),/Handover @ 750 ms/)
  assert.match(await hoCard.textContent(),/6\.87 m.*FAIL/s)
  const hoExport=page.waitForEvent('download')
  await page.locator('#mjAuditExport').click()
  const savedHo=JSON.parse(readFileSync(await (await hoExport).path(),'utf8'))
  assert.equal(savedHo.handover.tick,75)
  assert.equal(savedHo.stability.handover_tick,75)
  assert.equal(savedHo.stability.audit_identity.key,savedHo.audit_identity.key)

  // Restart at tick 102. Absolute decision ticks 175 and 180 are 730 and 780 ms away.
  await page.locator('#mjAuditExit').click()
  await page.locator('#mjSeek').evaluate(el=>{
    el.value='51'
    el.dispatchEvent(new Event('input',{bubbles:true}))
  })
  assert.match(await page.locator('#mjBadge').textContent(),/Step 102/)
  await page.locator('#mjDuration').fill('1.48')
  await page.locator('#mjRun').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditPolicy').textContent.includes('steps 102'))
  await page.locator('#mjAuditRun').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditDock').hidden)
  assert.equal(await hoPreset.textContent(),'730 ms')
  await hoPreset.click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditCards [data-run="handover"]')?.textContent.includes('730 ms'))
  const hoSlider=page.locator('#mjHandoverSlider')
  await hoSlider.press('ArrowRight')
  await page.waitForFunction(()=>document.querySelector('#mjAuditCards [data-run="handover"]')?.textContent.includes('780 ms'))
  await hoSlider.press('End')
  await page.waitForFunction(()=>document.querySelector('#mjAuditCards [data-run="handover"]')?.textContent.includes('1480 ms'))
  assert.equal(await page.locator('#mjHandoverVal').textContent(),'1480 ms (fixed replay)')
  await page.locator('#mjAuditScaleNum').fill('1.5')
  await page.locator('#mjDuration').fill('2.5')

  // Switch to Seed 21 (illustrative paired start) -> test interactive Feedback Handover (750 ms PASS / 1000 ms FAIL), sweep, stability, and .aiworld reopen!
  await page.locator('#mjStartSeed').selectOption('21')
  await page.waitForFunction(()=>document.querySelector('#mjAuditDock').hidden&&Number(document.querySelector('#mjSeek').max)===0)
  await page.locator('#mjRun').click()
  await page.waitForFunction(()=>document.querySelector('#mjCheck').textContent.includes('Replay verified')&&document.querySelector('#mjAuditPolicy').textContent.includes('Verified frozen AI policy'))
  await page.locator('#mjAuditRun').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditDock').hidden&&!document.querySelector('#mjAuditHandoverBar').hidden)
  await page.locator('#mjAuditHandoverBar .auditHoPresets button[data-ho-ms="750"]').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditCards .auditCard[data-run="handover"]')?.textContent.includes('750 ms'))
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="handover"]').textContent(),/8\.24 m.*PASS/s,'Seed 21 at 750 ms handover must PASS (~8.24 m)')
  assert.match(await page.locator('#mjAuditPlot svg').textContent(),/handover 750 ms/)
  await page.waitForTimeout(300)
  await page.screenshot({path:resolve(evidenceDir,'editor_learned_agent_handover.png')})

  // Check 1000 ms handover on Seed 21 -> FAIL (~7.74 m)!
  await page.locator('#mjAuditHandoverBar .auditHoPresets button[data-ho-ms="1000"]').click()
  await page.waitForFunction(()=>document.querySelector('#mjAuditCards .auditCard[data-run="handover"]')?.textContent.includes('1000 ms'))
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="handover"]').textContent(),/7\.74 m.*FAIL/s,'Seed 21 at 1000 ms handover must FAIL (~7.74 m)')

  // Sweep handover -> verify sweep rows and 32-start exploratory cohort context (both protocols visible)!
  await page.locator('#mjAuditHoSweep').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditPaneHandover').hidden&&document.querySelectorAll('#mjAuditHoOut tbody tr').length>=11)
  assert.equal(await page.locator('#mjAuditHoCohort').isHidden(),false,'32-start exploratory cohort context should display for HalfCheetah 1.5x')
  const cohTxt=await page.locator('#mjAuditHoCohort').textContent()
  assert.match(cohTxt,/22, 19, 22.*22, 19, 14.*5\/32/s,'Cohort context must show both rematched and same-100Hz-log protocols and 5/32 intersection')
  assert.match(cohTxt,/11, 7, 10.*11, 3, 3.*0\/32/s,'Cohort context must show 1000 ms both-protocol numbers and 0/32 intersection')
  await page.locator('#mjAuditHoOut tbody tr[data-ho-tick="75"]').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditPaneCompare').hidden&&document.querySelector('#mjAuditCards .auditCard[data-run="handover"]')?.textContent.includes('750 ms'))
  assert.match(await page.locator('#mjAuditGlossary').textContent(),/Replay ✓.*Fixed vs\. Feedback.*Stability/s,'Inline plain-English glossary should distinguish replay, feedback, and stability')

  // Stability check with handover_tick=75 on Seed 21 -> STABLE (3/3) across 100/200/400 Hz!
  await page.locator('#mjAuditDockStab').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditPaneStab').hidden&&document.querySelector('#mjAuditStabBadge').textContent.includes('STABLE (3/3)'))
  assert.match(await page.locator('#mjAuditStabOut').textContent(),/Handover @ 750 ms/)
  await page.locator('#mjAuditTabCompare').click()

  // Save Seed 21 + handover .aiworld, reopen -> Replay verified + trajectory-consistent frozen policy + Handover @ 750 ms restored!
  const agDlP=page.waitForEvent('download')
  await page.locator('#mjSave').click()
  const agBytes=readFileSync(await (await agDlP).path())
  const agJson=JSON.parse(agBytes.toString('utf8'))
  assert.equal(agJson.world.context.extensions['mujoco.native'].noise_seed,21,'Saved .aiworld must preserve noise_seed=21')
  assert.equal(agJson.world.context.extensions['mujoco.native'].audit?.handover_tick,75,'Saved .aiworld must preserve handover_tick=75')
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))
  await page.locator('#picker').setInputFiles({name:'halfcheetah-sac-audit.aiworld',mimeType:'application/json',buffer:agBytes})
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjCheck').textContent.includes('Replay verified')&&!document.querySelector('#mjAuditDock').hidden)
  assert.match(await page.locator('#mjAuditPolicy').textContent(),/Verified frozen AI policy.*trajectory-consistent/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="handover"]').textContent(),/750 ms.*PASS/s)

  // Tamper weights_sha256 in saved .aiworld -> Replay verified preserved, claims disabled with explicit mismatch!
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))
  const tamperWorld=JSON.parse(agBytes.toString('utf8'))
  tamperWorld.world.context.extensions['mujoco.native'].controller_recipe.weights_sha256='0'.repeat(64)
  tamperWorld.world.context.extensions['mujoco.native'].policy_provenance.recipe.weights_sha256='0'.repeat(64)
  await page.locator('#picker').setInputFiles({name:'halfcheetah-tampered.aiworld',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(tamperWorld))})
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjCheck').textContent.includes('Replay verified'))
  assert.match(await page.locator('#mjAuditPolicy').textContent(),/Replay only:.*SHA-256/)
  assert.equal(await page.locator('#mjAuditRun').isDisabled(),true,'Audit must stay disabled when saved policy SHA-256 mismatches')
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))

  // --- PART 2J: Independently Supplied External Feedforward Agent (No Repo Edits!) ---
  const extDir=resolve('examples/external_agents/cartpole_mlp')
  await page.locator('#picker').setInputFiles(resolve(extDir,'cart_pole.xml'))
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjTitle').textContent.includes('ExternalCartPole'))
  // Starts with zero compatible bundled policies, yet Frozen AI policy mode is selectable to load external files!
  assert.equal(await page.locator('#mjLearnedPolicy').inputValue(),'','External model must start with zero bundled policies')
  await page.locator('#mjMode').selectOption('learned')
  await page.waitForFunction(()=>!document.querySelector('#mjLearnedBox').hidden)

  // 1. Upload wrong-channel external bundle -> MUST show explicit incompatibility error and keep audit disabled!
  await page.locator('#mjPolicyFile').setInputFiles(resolve(extDir,'cart_pole_wrong_channel.aipolicy.json'))
  await page.waitForFunction(()=>!document.querySelector('#mjLearnedErr').hidden)
  const errTxt=await page.locator('#mjLearnedErr').textContent()
  assert.match(errTxt,/Joint channel order mismatch.*hinge.*slider/s,'Wrong-channel upload must show explicit channel mismatch, got: '+errTxt)
  assert.equal(await page.locator('#mjAuditRun').isDisabled(),true)

  // 2. Upload valid external policy as a paired 2-file upload (policy_spec.json + .npz) -> accepted cleanly!
  await page.locator('#mjPolicyFile').setInputFiles([
    resolve(extDir,'cart_pole_policy_spec.json'),
    resolve(extDir,'cart_pole_mlp_weights.npz')
  ])
  await page.waitForFunction(()=>document.querySelector('#mjLearnedErr').hidden&&document.querySelector('#mjLearnedPolicy').value==='external-cartpole-mlp-v1')
  assert.match(await page.locator('#mjLearnedMeta').textContent(),/External ·.*50 Hz/)

  // 3. Simulate on Tilted start (key 0), set compound goal, run 2.0x cart counterfactual audit & stability!
  await page.locator('#mjKey').selectOption('0')
  await page.waitForFunction(()=>Number(document.querySelector('#mjSeek').max)===0)
  await page.locator('#mjDuration').fill('2.5')
  await page.locator('#mjRun').click()
  await page.waitForFunction(()=>document.querySelector('#mjCheck').textContent.includes('Replay verified')&&document.querySelector('#mjAuditPolicy').textContent.includes('Verified frozen AI policy'))
  await page.locator('#mjPrompt').fill('Move cart by at least 0.45 m along +X and keep tip above 0.75 m')
  await page.locator('#mjPrompt').dispatchEvent('input')
  await page.locator('#mjAuditBody').selectOption('1')
  await page.locator('#mjAuditBox .auditPresets button[data-scale="2.0"]').click()
  await page.locator('#mjAuditRun').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditDock').hidden&&document.querySelector('#mjAuditDockSub').textContent.includes('2.00×'))
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="original"]').textContent(),/PASS/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="fixed_replay"]').textContent(),/FAIL/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="reactive"]').textContent(),/PASS/)
  await page.locator('#mjAuditDockStab').click()
  await page.waitForFunction(()=>!document.querySelector('#mjAuditPaneStab').hidden&&document.querySelector('#mjAuditStabBadge').textContent.includes('STABLE (3/3)'))
  await page.locator('#mjAuditTabCompare').click()
  await page.waitForTimeout(250)
  await page.screenshot({path:resolve(evidenceDir,'editor_external_agent_audit.png')})

  // 4. Save .aiworld and reopen standalone -> Replay verified + trajectory-consistent policy + restored comparison!
  const extDlP=page.waitForEvent('download')
  await page.locator('#mjSave').click()
  const extWorldBytes=readFileSync(await (await extDlP).path())
  const extWorldJson=JSON.parse(extWorldBytes.toString('utf8'))
  assert.equal(extWorldJson.world.context.extensions['mujoco.native'].external_policy?.spec?.policy_id,'external-cartpole-mlp-v1','Saved .aiworld must embed external_policy for portable reopen')
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))
  await page.locator('#picker').setInputFiles({name:'external-cartpole-audit.aiworld',mimeType:'application/json',buffer:extWorldBytes})
  await page.waitForFunction(()=>document.body.classList.contains('native')&&document.querySelector('#mjCheck').textContent.includes('Replay verified')&&!document.querySelector('#mjAuditDock').hidden)
  assert.match(await page.locator('#mjAuditPolicy').textContent(),/Verified frozen AI policy.*trajectory-consistent/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="original"]').textContent(),/PASS/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="fixed_replay"]').textContent(),/FAIL/)
  assert.match(await page.locator('#mjAuditCards .auditCard[data-run="reactive"]').textContent(),/PASS/)
  await page.locator('#mjClose').click()
  await page.waitForFunction(()=>!document.body.classList.contains('native'))

  // --- PART 3: Loopback 403 security guard ---
  const denied=await page.request.post(url+'/api/hidden',{data:{op:'status'}})
  assert.equal(denied.status(),403)

  assert.deepEqual(errors,[],'Unexpected page errors: '+errors.join('; '))
  console.log('Full E2E test passed (tether demo, recording export/import, malformed reject, branch isolation, calibrated .aiworld save/reopen, exact native risk verdict, 403 guard).')
}finally{
  await browser.close()
  server.kill()
}
