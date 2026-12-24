// End-to-end Playwright tests for the full AI-assistant paste workflow:
// type sentence -> copy instructions -> paste first answer (with defect) ->
// inspect underlined sentence & claim failures -> copy repair -> paste fix ->
// confirm checks -> search -> 3-rate verified replay!
// Counts exact user clicks for all 4 scenarios. Screenshots go to the test output folder.
// To refresh the 2 pictures in BUILD_WITH_AI.md, run: node ai-flow.test.mjs --update-docs
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { chromium } from 'playwright'
import { out } from './test-env.mjs'
import { SCENE_FORMAT, SCENE_VERSION } from './src/scene-ir.js'

const picture = name => process.argv.includes('--update-docs') ? 'docs/' + name : out(name)

const scenarios = [
  {
    id: 'flow_01_table_plate',
    sentence: 'A plate and two forks sitting on a table, with a ball. Knock the plate off the table.',
    // First assistant reply: forgot the table (put plate & forks on the floor!)
    badReply: `Here is your scene:\n\`\`\`json\n${JSON.stringify({
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Plate and forks', actor: 'ball',
      goal: 'Knock the plate off the table',
      goal_checks: [{ kind: 'move', target: 'plate', value: 0.3 }],
      claims: [
        { phrase: 'two forks', parts: ['fork_1', 'fork_2'], count: 2 },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
      ],
      parts: [
        { id: 'plate', kind: 'cylinder', name: 'Plate', pos: [0.5, 0.025, 0], radius: 0.16, height: 0.05, dynamic: true, mass: 0.4, color: '#f6f6f3' },
        { id: 'fork_1', kind: 'box', name: 'Fork 1', pos: [0.5, 0.02, -0.35], size: [0.22, 0.04, 0.06], dynamic: true, mass: 0.1, color: '#797c86' },
        { id: 'fork_2', kind: 'box', name: 'Fork 2', pos: [0.5, 0.02, 0.35], size: [0.22, 0.04, 0.06], dynamic: true, mass: 0.1, color: '#797c86' },
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-0.85, 0.14, 0], radius: 0.14, dynamic: true, mass: 1.0, color: '#df3e36' },
      ],
    }, null, 2)}\n\`\`\``,
    expectErrorRe: /table|plate/i,
    // Fixed reply after repair prompt
    fixedReply: JSON.stringify({
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Table with plate and forks', actor: 'ball',
      goal: 'Knock the plate off the table',
      goal_checks: [{ kind: 'offSupport', subject: 'plate', support: 'tbl.top' }],
      claims: [
        { phrase: 'A plate and two forks sitting on a table', parts: ['plate', 'fork_1', 'fork_2'], count: 3, relation: 'on', of: 'tbl.top' },
        { phrase: 'two forks', parts: ['fork_1', 'fork_2'], count: 2 },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
      ],
      parts: [
        { id: 'plate', kind: 'cylinder', name: 'Plate', place: { relation: 'on_top_of', of: 'tbl.top', offset: [0.65, 0] }, radius: 0.16, height: 0.05, dynamic: true, mass: 0.35, color: '#f6f6f3' },
        { id: 'fork_1', kind: 'box', name: 'Fork 1', place: { relation: 'on_top_of', of: 'tbl.top', offset: [0.5, -0.4] }, size: [0.22, 0.04, 0.06], dynamic: true, mass: 0.1, color: '#797c86' },
        { id: 'fork_2', kind: 'box', name: 'Fork 2', place: { relation: 'on_top_of', of: 'tbl.top', offset: [0.5, 0.4] }, size: [0.22, 0.04, 0.06], dynamic: true, mass: 0.1, color: '#797c86' },
        { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'tbl.top', offset: [-0.85, 0] }, radius: 0.14, dynamic: true, mass: 1.2, color: '#df3e36' },
      ],
      groups: [{ id: 'tbl', use: 'table', pos: [0, 0, 0], params: { length: 2.2, width: 1.4, height: 0.9 } }],
    }, null, 2),
    needsConfirmChecks: true,
  },
  {
    id: 'flow_02_hurdles_between',
    sentence: 'Three hurdles between a ball and a crate 8 m away. Hit the crate without touching any hurdle.',
    // First assistant reply: only 2 hurdles + crate 3 m away + contradictory "hit h1" goal!
    badReply: JSON.stringify({
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Hurdles bad', actor: 'ball',
      goal: 'Hit the crate without touching any hurdle',
      goal_checks: [{ kind: 'hit', target: 'h1' }],
      claims: [
        { phrase: 'Three hurdles between a ball and a crate', parts: ['h1', 'h2'], count: 2, relation: 'between', of: ['ball', 'crate'] },
        { phrase: 'a crate 8 m away', parts: ['crate'], count: 1, distance: { from: 'ball', value: 8 } },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-4, 0.35, 0], radius: 0.35, dynamic: true, mass: 2.0, color: '#df3e36' },
        { id: 'h1', kind: 'box', name: 'Hurdle 1', pos: [-3.0, 0.45, 0], size: [0.2, 0.9, 2.2], color: '#efbf36' },
        { id: 'h2', kind: 'box', name: 'Hurdle 2', pos: [-2.0, 0.45, 0], size: [0.2, 0.9, 2.2], color: '#efbf36' },
        { id: 'crate', kind: 'box', name: 'Crate', pos: [-1.0, 0.6, 0], size: [1.0, 1.2, 1.2], color: '#4168e0' },
      ],
    }, null, 2),
    expectErrorRe: /phrase says 3|measured distance|Goal contradiction/i,
    screenshotBad: picture('ai-flow-claims-check.png'),
    fixedReply: JSON.stringify({
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Three hurdles & crate 8 m away', actor: 'ball',
      goal: 'Hit the crate without touching any hurdle',
      goal_checks: [
        { kind: 'hit', target: 'crate' },
        { kind: 'avoidAll', targets: ['h1', 'h2', 'h3'], type: 'hurdles' },
      ],
      claims: [
        { phrase: 'Three hurdles between a ball and a crate', parts: ['h1', 'h2', 'h3'], count: 3, relation: 'between', of: ['ball', 'crate'] },
        { phrase: 'a crate 8 m away', parts: ['crate'], count: 1, distance: { from: 'ball', value: 8 } },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-4, 0.35, 0], radius: 0.35, dynamic: true, mass: 2.0, color: '#df3e36' },
        { id: 'h1', kind: 'box', name: 'Hurdle 1', pos: [-1.5, 0.45, 0], size: [0.2, 0.9, 2.2], color: '#efbf36' },
        { id: 'h2', kind: 'box', name: 'Hurdle 2', pos: [0.0, 0.45, 0], size: [0.2, 0.9, 2.2], color: '#efbf36' },
        { id: 'h3', kind: 'box', name: 'Hurdle 3', pos: [1.5, 0.45, 0], size: [0.2, 0.9, 2.2], color: '#efbf36' },
        { id: 'crate', kind: 'box', name: 'Crate', pos: [4, 0.7, 0], size: [1.0, 1.4, 1.6], color: '#4168e0' },
      ],
    }, null, 2),
    screenshotSolved: picture('ai-flow-verified-replay.png'),
    needsConfirmChecks: true,
  },
  {
    id: 'flow_03_step_40cm',
    sentence: 'A step 40 cm high, a ball and a target behind the step. Hit the target.',
    // First assistant reply: step was 90 cm high instead of 40 cm!
    badReply: JSON.stringify({
      format: SCENE_FORMAT, version: SCENE_VERSION, name: '90 cm step', actor: 'ball',
      goal: 'Hit the target',
      claims: [
        { phrase: 'A step 40 cm high', parts: ['step'], count: 1, size: { axis: 'y', value: 0.4 } },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
        { phrase: 'a target behind the step', parts: ['target'], count: 1, relation: 'behind', of: 'step' },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.8, color: '#df3e36' },
        { id: 'step', kind: 'box', name: 'Step', pos: [0, 0.45, 0], size: [1.0, 0.9, 2.4], color: '#8a7a68' },
        { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.6, 0], size: [0.7, 1.2, 1.4], color: '#4168e0' },
      ],
    }, null, 2),
    expectErrorRe: /0\.90 m.*expected 0\.40 m/i,
    fixedReply: JSON.stringify({
      format: SCENE_FORMAT, version: SCENE_VERSION, name: '40 cm step', actor: 'ball',
      goal: 'Hit the target',
      claims: [
        { phrase: 'A step 40 cm high', parts: ['step'], count: 1, size: { axis: 'y', value: 0.4 } },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
        { phrase: 'a target behind the step', parts: ['target'], count: 1, relation: 'behind', of: 'step' },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.8, color: '#df3e36' },
        { id: 'step', kind: 'box', name: 'Step', pos: [0, 0.2, 0], size: [1.0, 0.4, 2.4], color: '#8a7a68' },
        { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.6, 0], size: [0.7, 1.2, 1.4], color: '#4168e0' },
      ],
    }, null, 2),
    needsConfirmChecks: false, // Built-in parser! 0 confirmation clicks needed!
  },
  {
    id: 'flow_04_domino_chain',
    sentence: 'Five dominoes standing in a row. Push the first domino so the last falls.',
    // First assistant reply: omitted goal_checks -> "Needs goal checks" while STILL previewing the 3D dominoes!
    badReply: JSON.stringify({
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Domino chain', actor: 'dom_1',
      goal: 'Push the first domino so the last falls',
      claims: [{ phrase: 'Five dominoes standing in a row', parts: ['dom_1','dom_2','dom_3','dom_4','dom_5'], count: 5 }],
      parts: [],
      repeats: [{ kind: 'row', id: 'dom', count: 5, start: [-1.2, 0.71, 0], step: [0.58, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.18, 1.42, 0.86], dynamic: true, mass: 0.5, friction: 0.72, bounce: 0.05, color: '#15a79c' } }],
    }, null, 2),
    expectNeedsGoalChecks: true,
    fixedReply: JSON.stringify({
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Domino chain', actor: 'dom_1',
      goal: 'Push the first domino so the last falls',
      goal_checks: [{ kind: 'topple', target: 'dom_5', value: 60, causedBy: ['dom_1','dom_2','dom_3','dom_4','dom_5'] }],
      claims: [{ phrase: 'Five dominoes standing in a row', parts: ['dom_1','dom_2','dom_3','dom_4','dom_5'], count: 5 }],
      parts: [],
      repeats: [{ kind: 'row', id: 'dom', count: 5, start: [-1.2, 0.71, 0], step: [0.58, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.18, 1.42, 0.86], dynamic: true, mass: 0.5, friction: 0.72, bounce: 0.05, color: '#15a79c' } }],
    }, null, 2),
    needsConfirmChecks: true,
  },
]

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 820 } })
  const errors = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => { if (/^https?:/.test(r.url())) errors.push(r.url()) })

  for (const sc of scenarios) {
    let clicks = 0
    await page.goto(pathToFileURL('dist/Build-a-world.html').href)
    await page.waitForSelector('#builder[open]')

    // 1. Type the user's sentence
    await page.fill('#worldText', sc.sentence)
    await page.waitForTimeout(200)

    // 2. Click "Copy instructions for any AI assistant" (Click #1)
    await page.click('#buildCopyAi')
    clicks++
    const copiedInstr = await page.getAttribute('#buildCopyAi', 'data-last-copied')
    assert(copiedInstr.includes(sc.sentence), `${sc.id}: copied instructions must contain sentence`)
    assert(copiedInstr.includes('"claims"'), `${sc.id}: copied instructions must request claims`)

    // 3. Paste first (broken / incomplete) answer (0 clicks — textarea was auto-focused & selected!)
    await page.fill('#worldText', sc.badReply)
    await page.waitForFunction(() => document.querySelector('#buildSettleStatus')?.textContent.includes('Preflight & 2 s settle'), null, { timeout: 20000 })
    assert.equal(await page.isDisabled('#buildRun'), true, `${sc.id}: broken/incomplete first answer must block Build & search`)
    assert.equal(await page.isHidden('#buildCopyRepair'), false, `${sc.id}: Copy repair prompt button must appear`)

    if (sc.expectNeedsGoalChecks) {
      assert.match(await page.innerText('#buildActor'), /Needs goal checks/i, `${sc.id}: must display Needs goal checks`)
      assert.equal(await page.isHidden('#buildCanvas'), false, `${sc.id}: valid scene geometry must STILL preview when only goal wording failed`)
    } else {
      assert.match(await page.innerText('#buildCoverage'), sc.expectErrorRe, `${sc.id}: claims panel must show the exact failure`)
      assert(await page.locator('#buildRequestText u.uncovWord').count() >= 1, `${sc.id}: uncovered/failed words must be underlined in banner`)
    }

    if (sc.screenshotBad) {
      await page.screenshot({ path: sc.screenshotBad })
    }

    // 4. Click "Copy repair prompt" (Click #2)
    await page.click('#buildCopyRepair')
    clicks++
    const copiedRepair = await page.getAttribute('#buildCopyAi', 'data-last-copied')
    assert(copiedRepair.includes('goal_checks') && copiedRepair.includes('claims'), `${sc.id}: repair prompt must include schema for fresh chats`)

    // 5. Paste the fixed answer (0 clicks — textarea auto-selected!)
    await page.fill('#worldText', sc.fixedReply)
    await page.waitForFunction((wantConfirm) => {
      const ok = document.querySelector('#buildSettleStatus')?.textContent.includes('Preflight & 2 s settle')
      const noRed = document.querySelectorAll('#buildCoverage .claimRow.no').length === 0
      const noNeeds = !(document.querySelector('#buildActor')?.textContent || '').includes('Needs goal checks')
      const confirmReady = !wantConfirm || document.querySelector('#buildConfirmChecksWrap')?.hidden === false
      return ok && noRed && noNeeds && confirmReady
    }, sc.needsConfirmChecks, { timeout: 20000 })
    assert.equal(await page.locator('#buildRequestText u.uncovWord').count(), 0, `${sc.id}: fixed scene must have 0 underlined uncovered words`)

    // 6. Confirm assistant goal_checks if present (Click #3), then Build & search (Click #4 or #3)
    if (sc.needsConfirmChecks) {
      assert.equal(await page.isDisabled('#buildRun'), true, `${sc.id}: must wait for 1-click check confirmation`)
      await page.check('#buildConfirmChecks')
      clicks++
    } else {
      assert.equal(await page.isHidden('#buildConfirmChecksWrap'), true, `${sc.id}: built-in parser must NOT need extra confirmation click`)
    }
    assert.equal(await page.isDisabled('#buildRun'), false, `${sc.id}: Build & search must be enabled`)
    await page.click('#buildRun')
    clicks++

    // 7. Wait for search + automatic 3-rate replay verification (0 extra clicks to replay!)
    await page.waitForFunction(() => document.querySelector('#evidence')?.textContent.includes('Goal met at 120, 240 and 480 Hz'), null, { timeout: 90000 })
    const ev = await page.innerText('#evidence')
    assert.match(ev, /Goal met · replay verified/)
    assert.match(ev, /Goal met at 120, 240 and 480 Hz/)

    if (sc.screenshotSolved) {
      await page.waitForTimeout(600)
      await page.screenshot({ path: sc.screenshotSolved })
    }
    console.log(`  ✓ ${sc.id}: full repair-to-replay passed in ${clicks} clicks | ${await page.innerText('#goalStats')}`)
  }

  assert.deepEqual(errors, [], `Browser errors: ${errors.join('; ')}`)
  console.log('ALL 4 END-TO-END AI PASTE + REPAIR + VERIFY + REPLAY PLAYWRIGHT FLOWS PASSED!')
} finally {
  await browser.close()
}
