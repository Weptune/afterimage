// Reconstruct the original failures from the archived experiment. These labels
// are for diagnosis only. Fresh search never reads this file or its output.
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {guidedStart,selectGuided,scorePacket} from '../../src/guided-proposals.js'
import {cache,evidence,load,read,write,digest,meshFor,seeds} from './panel.mjs'
import {bridge,open} from './native.mjs'
import {alternative,fresh,extendWorlds} from './imported_launches.mjs'

const archive=read(new URL('diversity-evaluation.json',cache))
const report=read(new URL('diversity-evaluation.json',evidence))
assert.equal(digest(archive),report.audit.archive)
const cases=[]
const rpc=bridge()
try{
  await initPhysics()
  for(const op of ['load','loadMiss','loadGenerators','loadDiversity'])await rpc.request({op})
  assert.deepEqual(await rpc.request({op:'status'}),archive.meta.status)
  const worlds=load().filter(w=>w.split==='imported')
  await extendWorlds(worlds)
  for(const w of worlds){
    const panel=report.audit.coverage.filter(c=>c.world===w.id&&c.stage==='miss'&&!c.counts.intercept&&
      seeds.some(s=>c.counts['diversity-'+s]))
    if(!panel.length)continue
    const mesh=w.getMesh?await w.getMesh():await meshFor(w.id)
    const tasks=fresh(w,mesh,archive.meta.version)
    for(const c of panel){
      const t=tasks.find(t=>t.key===c.key)
      const row=archive.rows.find(r=>r.key===t.key)
      assert.equal(row.scene,digest(t))
      const env=await open(t,'rapier',rpc,mesh),g=guidedStart(env.adapter)
      const prefix=await env.run([...g.first.slice(1),...g.probes],true,true)
      const triples=results=>results.map(r=>[r.vel,r.pass,r.stamp])
      const probes=prefix.slice(-7)
      const call=(op,name,packet)=>rpc.request({op,name,packet})
      const raw=await alternative(t,env.adapter,probes,'intercept',seeds[0],call)
      assert.equal((await env.run(raw.bank.actions)).filter(r=>r.pass).length,0)
      for(const seed of seeds){
        if(!c.counts['diversity-'+seed])continue
        const trial=row.trials.find(x=>x.method==='diversity'&&x.seed===seed)
        assert(!trial.replay)
        assert.deepEqual(triples(prefix),trial.actions.slice(0,18))
        const {bank,reply}=await alternative(t,env.adapter,probes,'diversity',seed,call)
        assert.equal(digest(bank.actions),trial.bank)
        const rescored=await call('score','miss-'+seed,scorePacket(env.adapter,probes,bank))
        assert.deepEqual(rescored.scores,reply.scores)
        const results=await env.run(bank.actions,true,true)
        const chosen=selectGuided(bank,g.limit,reply).map(a=>bank.actions.findIndex(r=>r.vel===a.vel))
        assert.deepEqual(triples(chosen.map(i=>results[i])),trial.actions.slice(18))
        const order=results.map((_,i)=>i).sort((a,b)=>reply.scores[b]-reply.scores[a]||a-b)
        const winners=order.filter(i=>results[i].pass)
        assert.equal(winners.length,c.counts['diversity-'+seed])
        for(const i of winners){
          const [again]=await env.run([bank.actions[i]])
          assert(again.pass&&again.stamp===results[i].stamp)
        }
        console.log(c.key,seed,'pass ranks',winners.map(i=>order.indexOf(i)+1),'chosen',chosen.map(i=>order.indexOf(i)+1))
        cases.push({t,seed,prefix,bank,reply,results,order,winners,chosen})
      }
    }
  }
  assert.equal(cases.length,report.coverage.changes.intercept.gain.availableOnly)
  assert.deepEqual(await rpc.request({op:'status'}),archive.meta.status)
  write(new URL('selection-cases.json',cache),{archive:report.audit.archive,cases})
}finally{rpc.close()}
