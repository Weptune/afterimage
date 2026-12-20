import {build} from 'esbuild'
import {chromium} from 'playwright'
import {createHash} from 'node:crypto'
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {methodOrder} from './scene-cases.mjs'
const hash=()=>createHash('sha256').update(readFileSync('src/shot-model.json')).digest('hex')
const model=hash()
assert.equal(model,'44d80a01bc2c1f29424959b087e06cd924cbde4f9bc0db29db2b6608f4e789dc')
const slide=readFileSync('examples/Slide.afterimage','utf8')
const bundle=async(path,define={})=>(await build({entryPoints:[path],bundle:true,minify:true,target:'es2022',format:'iife',write:false,define})).outputFiles[0].text
const aware=process.argv.includes('--scene')
const routes=aware||process.argv.includes('--routes')
const source=await bundle(routes?'pilot/route-engine.mjs':'pilot/adaptive-engine.mjs',{__FUTURE_WORKER__:JSON.stringify(await bundle('src/worker.js'))})
const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
const smoke=process.argv.includes('--smoke'),ui=process.argv.includes('--ui')
const full=process.argv.includes('--full')
const file=(aware?'test-output/scene-':routes?'test-output/routes-':'test-output/adaptive-')+(ui?'ui':full?'full':'engine')+(smoke?'-smoke':'-heldout')+'.json'
mkdirSync('test-output',{recursive:true})
const records=[]
function save(){
  assert.equal(hash(),model)
  writeFileSync(file,JSON.stringify({browser:browser.version(),model,records}))
}
try{
  const engine=await browser.newPage()
  writeFileSync('test-output/adaptive-host.html','<!doctype html><title>Afterimage benchmarks</title>')
  await engine.goto(pathToFileURL('test-output/adaptive-host.html').href)
  engine.on('pageerror',err=>console.error(err))
  await engine.addScriptTag({content:source})
  await engine.evaluate(async()=>await setup())
  const measure=(index,repeat,cold)=>engine.evaluate(args=>measure(...args),[slide,index,repeat,cold])
  if(routes&&!ui){
    const run=(i,pass)=>engine.evaluate(args=>compareRoutes(...args),[i,pass,aware])
    for(let i=0;i<4;i++)await run(i,0)
    for(let pass=0;pass<(smoke?1:2);pass++){
      const n=aware?192:128
      for(let i=0;i<(smoke?2:n);i++){
        const j=pass?n-1-i:i
        records.push(...await run(smoke?i:j<128?200+j:500+j-128,pass))
        if((i+1)%32===0){save();console.log('Routes',pass,i+1)}
      }
    }
  }else if(full&&!ui){
    for(let i=0;i<(smoke?1:128);i++){
      records.push(...await engine.evaluate(args=>measure(...args),[slide,200+i,0,true,true]))
      if((i+1)%16===0){save();console.log('Full geometry',i+1)}
    }
  }else if(!ui){
    await measure(850,0,false)
    await measure(851,0,false)
    for(let pass=0;pass<(smoke?1:2);pass++){
      for(let i=0;i<(smoke?2:128);i++){
        records.push(...await measure(200+(pass?127-i:i),pass,false))
        if((i+1)%32===0){save();console.log('Warm',pass,i+1)}
      }
    }
    for(let i=0;i<(smoke?1:12);i++)records.push(...await measure(200+i,0,true))
  }else{
    const page=await browser.newPage({viewport:{width:1280,height:800}})
    page.on('pageerror',err=>console.error(err))
    await page.goto(pathToFileURL('dist/Afterimage.html').href)
    await page.waitForSelector('#boot',{state:'hidden'})
    for(let i=0;i<(smoke?1:aware?48:routes?32:12);i++){
      for(const f of routes?['relay','bank','window']:['standard','clutter','hard','slide']){
        const index=smoke?i:i<32?200+i:500+i-32
        const data=routes?await engine.evaluate(args=>routeFile(...args),[f,index,aware]):
          await engine.evaluate(args=>asFile(...args),[f,200+i,slide])
        await page.setInputFiles('#picker',{name:'Fixture.afterimage',mimeType:'application/json',buffer:Buffer.from(data.text)})
        await page.waitForFunction(n=>document.getElementById('title').textContent===n,data.name)
        const order=aware?methodOrder(index,0):routes?['geometry','hybrid']:['geometry','learned','hybrid','full']
        if(!routes&&Math.floor(i/4)%2)order.reverse()
        if(!aware)order.push(...order.splice(0,i%order.length))
        for(const method of order){
          const result=await page.evaluate(async({method,seconds,f,p,prompt})=>{
            const el=id=>document.getElementById(id)
            el('explore').click()
            el('horizon').value=seconds
            el('amount').value='16'
            el('strategy').value=method==='full'?'geometry':method
            if(p){
              el('actor').value='0'
              el('customLimits').checked=true
              for(const [id,key] of Object.entries({minSpeed:'min',maxSpeed:'max',lowY:'down',highY:'up',heading:'heading',spread:'spread'}))
                el(id).value=p[key]
            }
            el('goalText').value=prompt||(f==='slide'?'Hit the end bumper without touching obstacle 1':'Hit Goal without touching Barrier')
            el('goalText').dispatchEvent(new Event('input'))
            if(method!=='full')el('firstMode').click()
            el('showForecast').checked=false
            if(method!=='full'&&el('strategy').value!==method)throw Error('Unavailable method '+method)
            if(el('strategyLabel').hidden||el('runBatch').disabled)throw Error(el('interpretation').textContent)
            const results=[]
            for(const cold of method==='full'?[true]:[true,false]){
              await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))
              const t0=performance.now()
              await new Promise((resolve,reject)=>{
                const obs=new MutationObserver(()=>{
                  if(!el('applyLaunch').disabled&&!el('applyPanel').hidden&&
                    (method==='full'?!el('runBatch').hidden:el('runStatus').dataset.success!==undefined)){
                    obs.disconnect()
                    clearTimeout(timer)
                    resolve()
                  }
                })
                const timer=setTimeout(()=>{obs.disconnect();reject(Error(el('runStatus').textContent))},15000)
                obs.observe(el('applyLaunch'),{attributes:true})
                el('runBatch').click()
              })
              if(el('applyLaunch').disabled)throw Error('Replay unavailable')
              const ms=performance.now()-t0
              const calls=method==='full'?16:+el('runStatus').textContent.match(/(\d+) \/ 16/)[1]
              const solved=el('evidence').textContent.includes('replay verified')
              results.push({cold,method,family:f,ms,calls,solved})
            }
            el('exitLab').click()
            return results
          },{method,seconds:data.p?.seconds??data.seconds,f,p:data.p,prompt:data.prompt})
          for(const r of result)records.push({...r,seed:Number(data.name.split(' ')[1])})
        }
      }
      console.log('UI',i+1)
      save()
    }
  }
  save()
  console.log(file,records.length)
}finally{await browser.close()}
