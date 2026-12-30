const { chromium } = require(process.cwd() + '/sandbox/node_modules/playwright');
const fs = require('fs');
const path = require('path');

function assert(cond, msg) {
  if (!cond) throw new Error('ASSERTION FAILED: ' + msg);
}

(async () => {
  const port = process.argv[2];
  const screenshotPath = process.argv[3] || '';
  const exe = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  const br = await chromium.launch(fs.existsSync(exe) ? { executablePath: exe } : {});
  try {
    const ctx = await br.newContext({ viewport: { width: 1440, height: 960 } });
    const page = await ctx.newPage();
    const pageErrors = [];
    page.on('pageerror', e => pageErrors.push(String(e)));

    await page.goto('http://127.0.0.1:' + port);
    await page.waitForSelector('#btnExp:enabled');

    async function step(urlSuffix, actionFn) {
      const [resp] = await Promise.all([
        page.waitForResponse(r => r.url().endsWith(urlSuffix)),
        actionFn(),
      ]);
      if (!resp.ok()) throw new Error('HTTP ' + resp.status() + ': ' + (await resp.text()));
      await page.waitForTimeout(80);
      return await resp.json();
    }

    // Check v2 simulation label is explicitly shown
    const titleText = await page.locator('header h1').innerText();
    assert(titleText.includes('v2 Simulated Twin Pairs'), 'Missing v2 simulation label in header');

    // 1. Exact ui.cjs reproduction sequence: rough patch -> Test 4 -> verify A -> select A000 -> move goal
    const exp = await step('run_experiment', () => page.click('#btnExp'));
    assert(exp.scenario_key === 'tabletop_rough_patch', 'Expected tabletop_rough_patch');

    const v1 = await step('verify', () => page.click('#btnVerA'));
    const verBefore = await page.locator('#verA').innerText();
    assert(verBefore.includes(v1.action_id), 'Expected verified action ID in #verA');
    assert(verBefore.includes('SIMULATED HIDDEN-WORLD GRADE'), 'Missing simulated-grade epistemic distinction');

    const chosenAlt = v1.action_id === 'A000' ? 'A001' : 'A000';
    await step('retarget', () => page.selectOption('#candSelect', chosenAlt));
    const verAfterCand = await page.locator('#verA').innerText();
    assert(!verAfterCand.includes('PASS') && !verAfterCand.includes(v1.action_id),
      'Stale verification stayed visible after candidate change: ' + verAfterCand);

    await step('retarget', () => page.locator('#cvA').click({ position: { x: 115, y: 120 } }));
    const verAfterGoal = await page.locator('#verA').innerText();
    const selNow = await page.locator('#candSelect').inputValue();
    const gridA = await page.locator('#gridA').innerText();
    assert(selNow === chosenAlt, 'Selector drifted from ' + chosenAlt + ' to ' + selNow);
    assert(gridA.includes('Focused ' + chosenAlt + ' (bound: ' + chosenAlt),
      'Focused graph drifted from authoritative selection ' + chosenAlt + ': ' + gridA);
    assert(!verAfterGoal.includes('PASS') && !verAfterGoal.includes(v1.action_id),
      'Stale verification stayed visible after moving goal: ' + verAfterGoal);

    // Fresh verify MUST check chosenAlt and display its actual outcome!
    const v2 = await step('verify', () => page.click('#btnVerA'));
    assert(v2.action_id === chosenAlt, 'Verify checked wrong action: ' + v2.action_id + ' vs ' + chosenAlt);
    const verFresh = await page.locator('#verA').innerText();
    assert(verFresh.includes(chosenAlt), 'Fresh verify text missing ' + chosenAlt);

    if (screenshotPath) {
      fs.mkdirSync(path.dirname(screenshotPath), { recursive: true });
      await page.screenshot({ path: screenshotPath, fullPage: true });
    }

    // 2. Delayed/stale async verify response MUST be dropped when user edits state mid-flight!
    let releaseDelayedVerify;
    const delayedGate = new Promise(res => { releaseDelayedVerify = res; });
    await page.route('**/api/verify', async route => {
      const resp = await route.fetch();
      const body = await resp.text();
      await delayedGate;
      await route.fulfill({ status: resp.status(), contentType: 'application/json', body });
    });
    const staleClick = page.click('#btnVerA');
    await page.waitForTimeout(80);
    // Edit candidate while old verify is still in flight -> bumps STATE_EPOCH & clears #verA!
    await step('retarget', () => page.selectOption('#candSelect', ''));
    releaseDelayedVerify();
    await staleClick;
    await page.waitForTimeout(150);
    const verAfterDelayed = await page.locator('#verA').innerText();
    assert(!verAfterDelayed.includes(chosenAlt), 'Delayed stale verify overwrote UI: ' + verAfterDelayed);
    await page.unroute('**/api/verify');

    // 3. Two independent browser tabs MUST NOT share mutable server state!
    const page2 = await ctx.newPage();
    page2.on('pageerror', e => pageErrors.push(String(e)));
    await page2.goto('http://127.0.0.1:' + port);
    await page2.waitForSelector('#btnExp:enabled');
    await page2.selectOption('#scenarioSelect', 'arm_slipping_belt');
    const [rArm] = await Promise.all([
      page2.waitForResponse(r => r.url().endsWith('load_pair')),
      page2.click('#btnLoad'),
    ]);
    const armState = await rArm.json();
    assert(armState.domain === 'arm', 'Tab 2 failed to load arm');
    // Tab 1 MUST STILL be on tabletop_rough_patch when retargeted!
    const tab1Ret = await step('retarget', () => page.locator('#cvA').click({ position: { x: 220, y: 150 } }));
    assert(tab1Ret.domain === 'tabletop' && tab1Ret.scenario_key === 'tabletop_rough_patch',
      'Cross-tab state corruption! Tab 1 saw ' + tab1Ret.scenario_key);
    assert(tab1Ret.session_id !== armState.session_id, 'Tabs shared same session_id!');

    assert(pageErrors.length === 0, 'Browser page errors: ' + pageErrors.join('; '));
    console.log('ALL_BROWSER_ASSERTIONS_PASSED', JSON.stringify({
      tab1_session: tab1Ret.session_id,
      tab2_session: armState.session_id,
      verified_alt_id: v2.action_id,
      verified_alt_pass: v2.pass_verified,
      screenshot: screenshotPath,
    }));
  } finally {
    await br.close();
  }
})().catch(e => {
  console.error(e);
  process.exitCode = 1;
});
