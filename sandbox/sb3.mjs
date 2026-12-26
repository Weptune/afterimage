import { openBrowser } from './test-env.mjs'
import { pathToFileURL } from 'node:url'
const browser = await openBrowser(), page = await browser.newPage({ viewport: { width: 1360, height: 840 } }); page.on('pageerror', e => console.log('ERR', e.stack ?? e)); page.on('console', m => console.log('LOG', m.text()))
await page.goto(pathToFileURL(process.cwd() + '/dist/Afterimage.html').href + '#film')
await page.setInputFiles('#film input[type=file]', '/tmp/lf/promise.json'); await page.waitForTimeout(1500); console.log(await page.innerText('.fmStatus')); await page.setInputFiles('#film input[type=file]', process.argv[2])
for (let k = 0; k < 60; k++) { await page.waitForTimeout(1500); if (await page.isVisible('.fmJudge')) { console.log(await page.innerText('.fmJudge')); await page.waitForTimeout(500); break } } console.log(await page.evaluate(() => [...document.querySelectorAll('#film section')].map(s => s.className + s.hidden).join(' '))); await page.screenshot({ path: '/tmp/lf/p5.png' }); await browser.close(); process.exit()
