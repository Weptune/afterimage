import {build} from 'esbuild'
import {chromium} from 'playwright'
import {createHash} from 'node:crypto'
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {indices} from './stages.mjs'
const hash=()=>createHash('sha256').update(readFileSync('src/shot-model.json')).digest('hex')
const digest=hash()
assert.equal(digest,'44d80a01bc2c1f29424959b087e06cd924cbde4f9bc0db29db2b6608f4e789dc')
const bundle=async(path,define={})=>(await build({entryPoints:[path],bundle:true,minify:true,target:'es2022',format:'iife',write:false,define})).outputFiles[0].text
const source=await bundle('pilot/stage-engine.mjs',{__FUTURE_WORKER__:JSON.stringify(await bundle('src/worker.js'))})
const smoke=process.argv.includes('--smoke')
const path='test-output/stage-'+(smoke?'smoke':'records')+'.json'
mkdirSync('test-output',{recursive:true})
const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
const records=[]
try{
  const page=await browser.newPage()
  writeFileSync('test-output/stage-host.html','<!doctype html><title>Stage benchmark</title>')
  await page.goto(pathToFileURL('test-output/stage-host.html').href)
  page.on('pageerror',err=>console.error(err))
  await page.addScriptTag({content:source})
  await page.evaluate(async()=>await setup())
  const run=(i,p)=>page.evaluate(args=>stageRun(...args),[i,p])
  for(let i=0;i<2;i++)await run(i,0)
  for(const pass of [0,1]){
    const order=smoke?[3,4]:indices.slice()
    if(pass)order.reverse()
    for(const i of order){
      records.push(...await run(i,pass))
      if(records.length%128===0||i===order.at(-1)){
        assert.equal(hash(),digest)
        writeFileSync(path,JSON.stringify({browser:browser.version(),digest,records}))
        console.log(path,records.length)
      }
    }
  }
}finally{await browser.close()}
