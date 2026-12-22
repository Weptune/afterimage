// Matched-branch timing. Share and charge identical prefix and bank work to
// each branch. No candidate labels are materialized until selection finishes.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync,mkdirSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {guidedStart,scorePacket} from '../../src/guided-proposals.js'
import {load,tasks,meshFor,seeds,digest,cache,evidence,read} from './panel.mjs'
import {bridge,open} from './native.mjs'
import {alternative,extendWorlds,fresh} from './imported_launches.mjs'
import {sources,strategies,select,indices,descending} from './selection.mjs'

const rpc=bridge(),call=(op,name,packet)=>rpc.request({op,name,packet})
const verify=process.argv.includes('--verify'),resume=process.argv.includes('--resume')
const version='selection-imports-v1'
const file=new URL('selection-timed.json',cache)
const stamp=r=>[r.vel,r.pass,r.stamp]
const rotate=(arr,n)=>arr.slice(n%arr.length).concat(arr.slice(0,n%arr.length))

async function prefix(env){
  const start=performance.now()
  const g=guidedStart(env.adapter),rows=[]
  const actions=[...g.first.slice(1),...g.probes]
  assert.equal(actions.length,18)
  assert.equal(g.limit,5)
  for(const a of actions){
    const [r]=await env.run([a],true,true)
    rows.push(r)
    if(r.pass){
      const [again]=await env.run([a])
      assert(again.pass&&again.stamp===r.stamp)
      break
    }
  }
  return {rows,ms:performance.now()-start}
}

async function branch(env,t,rows,bank,reply,method){
  const start=performance.now()
  const chosen=select(t,rows,bank,reply,method)
  const selectionMs=performance.now()-start
  const tested=[]
  for(const a of chosen){
    const [r]=await env.run([a])
    tested.push(r)
    if(r.pass){
      const [again]=await env.run([a])
      assert(again.pass&&again.stamp===r.stamp)
      break
    }
  }
  const ms=performance.now()-start
  const ids=indices(bank,chosen)
  assert.equal(new Set(ids).size,5)
  return {method,ms,selectionMs,ids,tested:tested.map(stamp)}
}

async function search(env,t,i){
  const {rows,ms}=await prefix(env)
  const row={key:t.key,world:t.id,kind:t.kind,scene:digest(t),prefix:rows.map(stamp),prefixMs:ms,banks:[]}
  if(rows.at(-1).pass)return row
  for(const [j,seed] of rotate(seeds,i).entries()){
    for(const [k,source] of rotate(sources,i+j).entries()){
      const start=performance.now()
      const {bank,reply}=await alternative(t,env.adapter,rows.slice(-7),source,seed,call)
      const bankMs=performance.now()-start
      const trials=[]
      for(const method of rotate(strategies,i+2*j+k)){
        trials.push(await branch(env,t,rows,bank,reply,method))
      }
      row.banks.push({seed,source,hash:digest([bank,reply.scores]),bankMs,trials})
    }
  }
  return row
}

async function audit(env,t,row){
  const {rows}=await prefix(env)
  assert.deepEqual(rows.map(stamp),row.prefix)
  assert(row.prefixMs>0&&rows.length<=18)
  const early=rows.at(-1).pass
  const summary={key:t.key,early,banks:[]}
  if(early){
    assert.equal(row.banks.length,0)
    return summary
  }
  assert.equal(rows.length,18)
  assert.equal(row.banks.length,9)
  const probes=rows.slice(-7)
  let raw=null
  for(const seed of seeds)for(const source of sources){
    const log=row.banks.find(r=>r.seed===seed&&r.source===source)
    assert(log.bankMs>0&&log.trials.length===5)
    const {bank,reply}=await alternative(t,env.adapter,probes,source,seed,call)
    assert.equal(log.hash,digest([bank,reply.scores]))
    const rescored=await call('score','miss-'+seed,scorePacket(env.adapter,probes,bank))
    assert.deepEqual(reply.scores,rescored.scores)
    const detail={}
    const choices=strategies.map(method=>select(t,rows,bank,reply,method,detail))
    // Offline upper bound. All selectors have already committed to five IDs.
    const results=source==='intercept'&&raw?raw:await env.run(bank.actions,true,true)
    if(source==='intercept')raw=results
    const winners=descending(reply.scores).filter(i=>results[i].pass)
    const chosen={}
    for(const [i,method] of strategies.entries()){
      const trial=log.trials.find(a=>a.method===method)
      assert(trial.ms>=trial.selectionMs&&trial.selectionMs>0)
      assert.deepEqual(trial.ids,indices(bank,choices[i]))
      const checks=trial.ids.map(i=>results[i])
      const first=checks.findIndex(r=>r.pass)
      assert.deepEqual(trial.tested,checks.slice(0,first<0?5:first+1).map(stamp))
      if(first>=0){
        const [again]=await env.run([choices[i][first]])
        assert(again.pass&&again.stamp===checks[first].stamp)
      }
      // Actual trajectory spacing at matched observation times (metres).
      let gap=0
      for(let a=0;a<5;a++)for(let b=0;b<a;b++)for(let j=3;j<=90;j+=3){
        const x=checks[a].path,y=checks[b].path
        gap+=Math.hypot(x[j]-y[j],x[j+1]-y[j+1],x[j+2]-y[j+2])/300
      }
      chosen[method]={first:first+1,spacing:gap}
    }
    summary.banks.push({seed,source,count:winners.length,chosen,
      best:Object.fromEntries(['net','physics','fused'].map(k=>[k,winners.length?Math.min(...winners.map(i=>detail[k][i])):null]))})
  }
  return summary
}

async function main(){
  await initPhysics()
  for(const op of ['load','loadMiss','loadGenerators','loadDiversity'])await rpc.request({op})
  const status=await rpc.request({op:'status'})
  const old=read(new URL('diversity-evaluation.json',evidence))
  assert.deepEqual(old.meta.status,status)
  const worlds=load().filter(w=>w.split==='imported')
  await extendWorlds(worlds)
  assert.deepEqual(worlds.map(w=>[w.id,w.geometry]),old.meta.worlds)
  const prior=new Set(['guided','miss-evaluation','generator-evaluation','diversity-evaluation']
    .flatMap(tag=>Object.values(read(new URL(tag+'.json',evidence)).scenes)))
  const code=digest(['selection.mjs','selection_benchmark.mjs','native.mjs','imported_launches.mjs',
    '../../src/guided-proposals.js'].map(f=>readFileSync(new URL(f,import.meta.url),'utf8').replaceAll('\r','')))
  const meta={version,sources,strategies,seeds,status,worlds:old.meta.worlds,code}
  const folder=new URL(version+'-'+digest(meta)+'/',cache)
  mkdirSync(folder,{recursive:true})
  const data=verify?read(file):{meta,rows:[]}
  assert.deepEqual(data.meta,meta)
  const checks=[]
  if(!verify){
    const t=tasks(load().find(w=>w.split==='validation'))[0]
    const env=await open(t,'rapier',null)
    const g=guidedStart(env.adapter)
    const rows=await env.run([...g.first.slice(1),...g.probes],true,true)
    for(const seed of seeds)for(const source of sources){
      const {bank,reply}=await alternative(t,env.adapter,rows.slice(-7),source,seed,call)
      for(const m of strategies)select(t,rows.map(r=>({...r,pass:false})),bank,reply,m)
    }
  }
  let i=0
  for(const w of worlds){
    const mesh=w.getMesh?await w.getMesh():await meshFor(w.id)
    const part=new URL(w.id+'.json',folder)
    const saved=resume&&!verify&&existsSync(part)?read(part):null
    if(saved)assert.equal(saved.hash,digest(saved.rows))
    const pending=[]
    for(const t of fresh(w,mesh,version)){
      assert(!prior.has(digest(t)))
      const env=await open(t,'rapier',null,mesh)
      const row=verify?data.rows[i]:saved?saved.rows[pending.length]:await search(env,t,i)
      assert.deepEqual([row.key,row.scene],[t.key,digest(t)])
      if(verify)checks.push(await audit(env,t,row))
      pending.push(row)
      i++
    }
    if(!verify){
      data.rows.push(...pending)
      writeFileSync(part,JSON.stringify({rows:pending,hash:digest(pending)}))
    }
    console.log(w.id,i,Math.round(process.uptime()))
  }
  assert(i===276&&data.rows.length===i)
  assert.deepEqual(await rpc.request({op:'status'}),status)
  if(verify)writeFileSync(new URL('selection-audit.json',cache),JSON.stringify({archive:digest(data),checks}))
  else writeFileSync(file,JSON.stringify(data))
}
try{await main()}finally{rpc.close()}
