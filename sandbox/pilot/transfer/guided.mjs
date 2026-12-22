// Full triangle imports only. Stop at first success.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,renameSync,writeFileSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {planner} from '../../src/planner.js'
import {guidedStart,scorePacket,selectGuided} from '../../src/guided-proposals.js'
import {fresh,alternative,extendWorlds} from './imported_launches.mjs'
import {load,tasks,meshFor,seeds,digest,cache,evidence,read} from './panel.mjs'
import {bridge,open} from './native.mjs'
import {intercepts} from './intercepts.mjs'

const rpc=bridge()
const diversity=process.argv.includes('--diversity')
const generator=diversity||process.argv.includes('--generator')
const miss=generator||process.argv.includes('--miss')
const tag=diversity?'diversity-evaluation':generator?'generator-evaluation':miss?'miss-evaluation':'guided'
const methods=diversity?['guided','physical','intercept','generator','diversity']:
  generator?['guided','physical','trained','intercept','generator']:miss?['guided','physical','initial','frozen','trained']:
  ['guided','discarded','retained','physical','initial','frozen']
const version=diversity?'diversity-imports-v1':generator?'generator-imports-v1':miss?'miss-imports-v1':'guided-imports-v1'
const variants=['intercept','generator','diversity']
const resume=process.argv.includes('--resume')
const verify=process.argv.includes('--verify')
const file=new URL(tag+'.json',cache)

async function search(env,t,method,seed){
  const start=performance.now()
  const rows=[]
  let winner=null,probes=0,inference=0,inferenceMs=0,pool=null,stage=null
  async function run(actions,label,accept=true){
    for(const a of actions){
      const [r]=await env.run([a])
      rows.push(r)
      if(label==='probe')probes++
      if(accept&&r.pass){winner=r;stage=label;break}
    }
  }
  async function rank(op,name,packet){
    const before=performance.now()
    const reply=await rpc.request({op,name,packet})
    inference++
    inferenceMs+=performance.now()-before
    return reply
  }
  const model=(method==='trained'?'miss-':'mixed-')+seed
  const b=env.adapter
  if(method==='guided'){
    const plan=planner(b.scene,t.goal,t.params)
    for(let i=0;i<3&&!winner;i++)await run(plan(i,rows).filter(a=>a.id),'guided')
  }else if(method==='discarded'||method==='retained'){
    await run(b.probeActions(),'probe',method==='retained')
    if(!winner){
      const reply=await rank('propose',model,{...b.packet(rows),seed})
      const actions=b.actions(reply).slice(1)
      assert.equal(actions.length,16)
      await run(actions,'proposal')
    }
  }else{
    const g=guidedStart(b)
    await run(g.first.slice(1),'guided')
    if(!winner)await run(g.probes,'probe')
    if(!winner){
      const alt=variants.includes(method)?
        await alternative(t,b,rows.slice(-probes),method,seed,rank):null
      const bank=alt?.bank??g.bank(rows)
      assert(bank.actions.length>=g.limit)
      const reply=alt?alt.reply:method==='physical'?null:await rank('score',method==='initial'?'initial':model,
        scorePacket(b,rows.slice(-probes),bank))
      await run(selectGuided(bank,g.limit,reply),'refinement')
      pool=bank.actions
    }
  }
  let replay=null
  if(winner){
    const [again]=await env.run([{id:winner.id,vel:winner.vel}])
    assert(again.pass&&again.stamp===winner.stamp)
    replay=again.stamp
  }
  const ms=performance.now()-start
  assert(rows.length<=23&&(winner||rows.length===23))
  for(const {vel:[x,y,z]} of rows){
    const p=t.params,s=Math.hypot(x,z),a=Math.atan2(z,x)*180/Math.PI
    assert(s>=p.min-1e-6&&s<=p.max+1e-6&&y>=p.down&&y<=p.up)
    assert(Math.abs((a-p.heading+540)%360-180)<=p.spread+1e-6)
  }
  return {method,seed,ms,stage,probes,inference,inferenceMs,replay,bank:pool?digest(pool):null,
    actions:rows.map(r=>[r.vel,r.pass,r.stamp])}
}

function audit(row){
  for(const seed of seeds){
    const trials=row.trials.filter(t=>t.seed===seed)
    const by=Object.fromEntries(trials.map(t=>[t.method,t]))
    assert.equal(trials.length,methods.length)
    assert.deepEqual(Object.keys(by).sort(),[...methods].sort())
    for(const t of trials){
      assert(t.ms>0&&Number.isFinite(t.ms)&&t.actions.length<=23)
      assert.equal(t.stage!==null,t.replay!==null)
      const first=t.actions.findIndex((a,i)=>a[1]&&(t.method!=='discarded'||i>=7))
      assert.equal(t.replay,first<0?null:t.actions[first][2])
      assert(first<0?t.actions.length===23:first===t.actions.length-1)
    }
    if(!miss)assert.deepEqual(by.retained.actions,by.discarded.actions.slice(0,by.retained.actions.length))
    for(const m of generator?methods.slice(1):miss?['physical','initial','frozen','trained']:['physical','initial','frozen']){
      const r=by[m]
      assert.deepEqual(r.actions.slice(0,11),by.guided.actions.slice(0,11))
      assert.deepEqual(r.actions.slice(11,18),miss?by.physical.actions.slice(11,18):by.retained.actions.slice(0,r.probes))
      if(variants.includes(m))assert.equal(!!r.bank,!!by.physical.bank)
      else assert.equal(r.bank,by.physical.bank)
      if(miss)assert.equal(r.inference,Number(m!=='physical'&&!!r.bank))
    }
  }
}

// Use the same normalized command coordinates as selectGuided.
function spread(launches){
  const distances=launches.map((a,i)=>launches.map((b,j)=>i===j?Infinity:
    Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])/Math.sqrt(3)))
  const n=launches.length
  return {nearest:distances.reduce((sum,d)=>sum+Math.min(...d),0)/n,
    pair:distances.flat().reduce((sum,d)=>sum+(Number.isFinite(d)?d:0),0)/(n*(n-1))}
}

// Run only after timing is sealed. Find whether any of the same 96 candidates
// could have worked and independently verify the shortlist for every seed.
async function checkBank(env,row,task){
  const trials=row.trials.filter(t=>t.method!=='guided')
  const reference=trials[0]
  const g=guidedStart(env.adapter)
  const prefix=await env.run([...g.first.slice(1),...g.probes].slice(0,Math.min(18,reference.actions.length)))
  const triples=rows=>rows.map(r=>[r.vel,r.pass,r.stamp])
  for(const t of trials)assert.deepEqual(triples(prefix),t.actions.slice(0,18))
  const info={key:row.key,world:row.id,kind:row.kind}
  if(prefix.some(r=>r.pass)){
    assert(trials.every(t=>t.replay&&!t.bank))
    return {...info,stage:reference.stage}
  }
  assert.equal(prefix.length,18)
  const bank=g.bank(prefix)
  const packet=scorePacket(env.adapter,prefix.slice(-7),bank)
  const results=await env.run(bank.actions)
  const observed=new Map(results.map(r=>[JSON.stringify(r.vel),r]))
  const counts={}
  const spreads={}
  for(const t of trials){
    if(variants.includes(t.method)){
      const {bank:other,reply}=await alternative(task,env.adapter,prefix.slice(-7),t.method,t.seed,
        (op,name,packet)=>rpc.request({op,name,packet}))
      assert.equal(t.bank,digest(other.actions))
      const scored=await rpc.request({op:'score',name:'miss-'+t.seed,packet:{...packet,launches:other.launches}})
      assert.deepEqual(reply.scores,scored.scores)
      const selected=selectGuided(other,g.limit,reply)
      const checks=await env.run(selected)
      const first=checks.findIndex(r=>r.pass)
      assert.deepEqual(triples(checks.slice(0,first<0?5:first+1)),t.actions.slice(18))
      const key=t.method+'-'+t.seed
      const id=t.method==='intercept'?'intercept':key
      if(diversity){
        assert.equal(selected.length,5)
        const shortlist=selected.map(a=>other.launches[other.actions.findIndex(r=>r.vel===a.vel)])
        spreads[key]={all:spread(other.launches),five:spread(shortlist),hits:checks.filter(r=>r.pass).length}
      }
      if(!Object.hasOwn(counts,id)){
        const all=await env.run(other.actions)
        counts[id]=all.filter(r=>r.pass).length
      }
      if(t.replay)assert(counts[id]>0)
      continue
    }
    assert.equal(t.bank,digest(bank.actions))
    const name=t.method==='initial'?'initial':(t.method==='trained'?'miss-':'mixed-')+t.seed
    const reply=t.method==='physical'?null:await rpc.request({op:'score',name,packet})
    const selected=selectGuided(bank,g.limit,reply)
    const checks=selected.map(a=>observed.get(JSON.stringify(a.vel)))
    const first=checks.findIndex(r=>r.pass)
    assert.deepEqual(triples(checks.slice(0,first<0?5:first+1)),t.actions.slice(18))
  }
  return {...info,stage:'miss',candidates:results.length,passes:results.filter(x=>x.pass).length,
    ...(generator?{counts}:{}),...(diversity?{spreads}:{})}
}

async function main(){
  await initPhysics()
  await rpc.request({op:'load'})
  let status=await rpc.request({op:'status'})
  assert.deepEqual(status,read(new URL('evaluation.json',evidence)).status)
  const worlds=load().filter(w=>w.split==='imported')
  assert.equal(worlds.length,18)
  if(miss){
    await rpc.request({op:'loadMiss'})
    status=await rpc.request({op:'status'})
    assert.equal(new Set(Object.values(status.weights)).size,13)
    if(generator){
      await rpc.request({op:'loadGenerators'})
      status=await rpc.request({op:'status'})
      assert.equal(new Set(Object.values(status.weights)).size,16)
      if(diversity){
        await rpc.request({op:'loadDiversity'})
        status=await rpc.request({op:'status'})
        assert.equal(new Set(Object.values(status.weights)).size,19)
      }
      console.log('Frozen scorers verified',status.device)
    }
    await extendWorlds(worlds)
  }
  const meta={version,methods,seeds,status,worlds:worlds.map(w=>[w.id,w.geometry])}
  const folder=new URL(version+'-'+digest(meta)+'/',cache)
  const data=verify?read(file):{meta,rows:[]}
  assert.deepEqual(data.meta,meta)
  mkdirSync(folder,{recursive:true})
  if(!verify){
    const t=tasks(load().find(w=>w.split==='validation'))[0]
    const env=await open(t,'rapier',rpc)
    for(const name of ['initial',...seeds.map(s=>'mixed-'+s),...(miss?seeds.map(s=>'miss-'+s):[])]){
      const packet=await env.probes()
      await rpc.request({op:'score',name,packet:{...packet,launches:Array(96).fill([0,0,0])}})
      if(generator&&name.startsWith('miss-'))await rpc.request({op:'generate',
        name:name.replace('miss-','launch-'),packet:{...packet,launches:intercepts(t)}})
      if(diversity&&name.startsWith('miss-'))await rpc.request({op:'generate',
        name:name.replace('miss-','diversity-'),packet:{...packet,launches:intercepts(t)}})
      if(!miss)await rpc.request({op:'propose',name,packet})
    }
    for(const m of methods)await search(env,t,m,seeds[0])
  }
  let i=0,verified=0
  const coverage=[]
  for(const w of worlds){
    const mesh=w.getMesh?await w.getMesh():await meshFor(w.id)
    const part=new URL(w.id+'.json',folder)
    const pending=[]
    const restored=!verify&&resume&&existsSync(part)?read(part):null
    if(restored)assert.equal(restored.hash,digest(restored.rows))
    for(const t of fresh(w,mesh,version)){
      const env=await open(t,'rapier',rpc,mesh)
      const row=verify?data.rows[i]:restored?restored.rows[pending.length]:
        {id:w.id,key:t.key,kind:t.kind,scene:digest(t),trials:[]}
      assert.deepEqual([row.id,row.key,row.scene],[w.id,t.key,digest(t)])
      if(verify){
        if(miss)coverage.push(await checkBank(env,row,t))
        for(const r of row.trials.filter(r=>r.replay)){
          const [v]=await env.run([{id:1,vel:r.actions.at(-1)[0]}])
          assert(v.pass&&v.stamp===r.replay)
          verified++
        }
      }else if(!restored){
        for(const [j,s] of seeds.entries()){
          const offset=(i+2*j)%methods.length
          for(const m of methods.slice(offset).concat(methods.slice(0,offset)))
            row.trials.push(await search(env,t,m,s))
        }
      }
      audit(row)
      pending.push(row)
      i++
    }
    if(!verify){
      data.rows.push(...pending)
      const tmp=new URL(w.id+'.tmp',folder)
      writeFileSync(tmp,JSON.stringify({hash:digest(pending),rows:pending}))
      renameSync(tmp,part)
    }
    console.log(w.id,i,Math.round(process.uptime()),verify?verified:'')
  }
  assert.equal(i,12*worlds.length)
  assert.equal(data.rows.length,i)
  assert.deepEqual(status,await rpc.request({op:'status'}))
  if(verify){
    writeFileSync(new URL(tag+'-audit.json',cache),JSON.stringify({verified,archive:digest(data),...(miss?{coverage}:{})}))
  }else writeFileSync(file,JSON.stringify(data))
}
try{await main()}finally{rpc.close()}
