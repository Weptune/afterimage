import { openBrowser } from './test-env.mjs'
import { pathToFileURL } from 'node:url'
const browser = await openBrowser(), page = await browser.newPage({ viewport: { width: 1360, height: 840 } }); page.on('pageerror', e => console.log(e.stack)); const t0 = Date.now(), T = () => ((Date.now() - t0) / 1000).toFixed(0)
await page.goto(pathToFileURL(process.cwd() + '/dist/Afterimage.html').href + '#film')
const cdp = await page.context().newCDPSession(page)
for (const f of process.argv.slice(2)) { if (process.env.PROF) { await cdp.send('Profiler.enable'); await cdp.send('Profiler.start') } await page.setInputFiles('#film input[type=file]', f); let last = ''; for (let k = 0; k < 90; k++) { await page.waitForTimeout(1000); const s = await page.evaluate(() => [document.querySelector('.fmBusy').hidden, document.querySelector('.fmBusy').innerText, document.querySelector('.fmBusy progress').value.toFixed(2), document.querySelector('.fmThing').hidden].join('|')); if (s !== last && k % 3 === 0) console.log(T(), s); last = s; if (/^true/.test(s) && /false$/.test(s)) break } console.log(T(), f, last)
  if (process.env.PROF) { const { profile: p } = await cdp.send('Profiler.stop'), m = {}, id = new Map(p.nodes.map(n => [n.id, n])); p.samples.forEach((s, i) => { const c = id.get(s).callFrame, k = c.functionName + ':' + c.lineNumber; m[k] = (m[k] || 0) + p.timeDeltas[i] / 1000 }); console.log(Object.entries(m).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([k, v]) => k + ' ' + (v | 0)).join(', ')) } }
await browser.close(); process.exit()
