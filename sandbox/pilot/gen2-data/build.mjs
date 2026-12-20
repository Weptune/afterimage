import assert from 'node:assert/strict'
import {Worker} from 'node:worker_threads'
import {existsSync,readFileSync,writeFileSync,mkdirSync,renameSync,statfsSync} from 'node:fs'
import {dirname,join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {gzipSync} from 'node:zlib'
import {parseArgs} from 'node:util'
import {availableParallelism} from 'node:os'
import {version,digest,roster,blockSize,slots,matrix,worlds} from './design.mjs'

export const root=fileURLToPath(new URL('../../test-output/gen2-data-v1/',import.meta.url))
const files=['design.mjs','physics.mjs','generate.mjs','build.mjs','../diverse/arenas.mjs','../diverse/metrics.mjs',
  '../diverse/protocol.mjs','../../package-lock.json','../../src/physics.js','../../src/runtime.js',
  '../../src/import.js','../../src/world.js','../../src/document.js','../../src/systems.js','../../src/mechanism.js']
export const hash=b=>createHash('sha256').update(b).digest('hex')
export const signature=()=>digest(files.map(file=>[file,digest(readFileSync(new URL(file,import.meta.url),'utf8').replaceAll('\r\n','\n'))]))
export const read=path=>JSON.parse(readFileSync(path,'utf8'))
function save(file,bytes){
  const tmp=file+'.'+process.pid+'.tmp'
  mkdirSync(dirname(file),{recursive:true})
  writeFileSync(tmp,bytes,{flag:'wx'})
  renameSync(tmp,file)
}
function finite(k,x){
  if(typeof x==='number'&&!Number.isFinite(x))throw Error('Invalid number '+k)
  return x
}
const encode=rows=>gzipSync(rows.map(x=>JSON.stringify(x,finite)+'\n').join(''),{level:4})
const json=obj=>JSON.stringify(obj,finite,2)+'\n'

async function processRows(jobs,count){
  const rows=[]
  let next=0
  async function run(){
    const worker=new Worker(new URL('./generate.mjs',import.meta.url))
    try{
      while(next<jobs.length){
        const i=next++
        rows[i]=await new Promise((resolve,reject)=>{
          const fail=e=>{worker.off('message',ok);reject(e)}
          const ok=row=>{
            worker.off('error',fail)
            if(row.error)reject(Error(JSON.stringify(row.job)+' '+row.error))
            else resolve(row)
          }
          worker.once('message',ok)
          worker.once('error',fail)
          worker.postMessage(jobs[i])
        })
      }
    }finally{await worker.terminate()}
  }
  await Promise.all(Array.from({length:Math.min(count,jobs.length)},run))
  return rows
}

function writeBlock(dir,key,training,rows){
  const files={}
  function store(file,data){
    const bytes=encode(data)
    const disk=statfsSync(dir)
    if(disk.bavail*disk.bsize<bytes.length+256*1024**2)throw Error('Low disk space. Resume this bank on a larger volume.')
    save(join(dir,file),bytes)
    files[file]={sha256:hash(bytes),bytes:bytes.length,records:data.length}
  }
  const outcomes=[]
  if(training){
    store('examples/'+key+'.jsonl.gz',rows)
    for(const r of rows)for(const pair of r.pairs)outcomes.push([pair.demoGap>=.05,pair.effectGap>=.2,false])
  }else{
    const inputs=new Map(),truth=[],worlds=[]
    for(const r of rows){
      worlds.push({id:digest(r.world),world:r.world})
      for(const pair of r.pairs){
        for(const q of pair.inputs)inputs.set(q.id,q)
        truth.push({source:r.source,geometry:r.geometry,family:r.family,...pair.spec,ids:pair.inputs.map(q=>q.id),
                    truth:pair.truth,checks:pair.checks})
        outcomes.push([pair.checks.demoGap>=.05,pair.checks.query.some(q=>q.informative),!!pair.checks.goal])
      }
    }
    store('public/'+key+'.worlds.gz',worlds.sort((a,b)=>a.id.localeCompare(b.id)))
    store('public/'+key+'.requests.gz',[...inputs.values()].sort((a,b)=>a.id.localeCompare(b.id)))
    store('private/'+key+'.answers.gz',truth)
  }
  return {key,files,geometry:rows.map(r=>r.geometry),pairs:outcomes.length,visible:outcomes.filter(a=>a[0]).length,
    ...(training?{separated:outcomes.filter(a=>a[1]).length}:{informative:outcomes.filter(a=>a[1]).length,goals:outcomes.filter(a=>a[2]).length})}
}

export async function build({out=root,split,d=24,p=0,layouts,passes=1,workers=4}){
  const training=['train','valid'].includes(split)
  assert(training||['pilot','test'].includes(split))
  const size=training?blockSize:worlds.base.length+worlds.novel.length
  assert(Number.isSafeInteger(layouts)&&layouts>0&&layouts%size===0,'Use complete blocks of '+size+' layouts')
  assert(Number.isSafeInteger(passes)&&passes>0&&(split==='train'||passes===1))
  assert(Number.isInteger(workers)&&workers>=1&&workers<=16)
  if(!training)assert(d===24&&p===0,'Evaluation is shared by all training rosters')
  const bank=training?'d'+d+'p'+p:'shared'
  const config={version,split,bank,size,code:signature(),...(training?{d,p,laws:roster(d,p),slots}:{})}
  const dir=join(out,split,bank)
  const manifest=join(dir,'manifest.json')
  const record=existsSync(manifest)?read(manifest):{config,blocks:{}}
  assert.deepEqual(record.config,config,'Different generator or roster. Use a fresh output root.')
  mkdirSync(dir,{recursive:true})
  for(let pass=0;pass<passes;pass++)for(let block=0;block<layouts/size;block++){
    const key='b'+block+'-r'+pass
    if(record.blocks[key]){
      for(const [file,{sha256}] of Object.entries(record.blocks[key].files)){
        assert.equal(hash(readFileSync(join(dir,file))),sha256,'Corrupt shard '+file)
      }
      continue
    }
    const start=performance.now()
    const rows=await processRows(Array.from({length:size},(_,i)=>({split,index:block*size+i,d,p,pass})),workers)
    assert.equal(new Set(rows.map(r=>r.geometry)).size,size)
    if(pass>0)assert.deepEqual(rows.map(r=>r.geometry),record.blocks['b'+block+'-r0'].geometry)
    else{
      const previous=new Set(Object.values(record.blocks).flatMap(r=>r.geometry))
      assert(rows.every(r=>!previous.has(r.geometry)))
    }
    const entry=writeBlock(dir,key,training,rows)
    record.blocks[key]=entry
    save(manifest,json(record))
    console.log(split,bank,key,entry.pairs,'pairs',entry.visible,'visible',
      training?entry.separated+' separated':entry.goals+' goals',Math.round((performance.now()-start)/1000)+'s')
  }
  return record
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values:v}=parseArgs({options:Object.fromEntries(['out','split','d','p','layouts','passes','workers'].map(k=>[k,{type:'string'}]))})
  const out=resolve(v.out??root)
  if(!v.split||v.split==='plan'){
    const plan=matrix()
    save(join(out,'matrix.json'),json(plan))
    console.log(plan.jobs.length,'factorial jobs specified. No physics generated and no training.')
  }else await build({out,split:v.split,d:Number(v.d??24),p:Number(v.p??0),layouts:Number(v.layouts),
                    passes:Number(v.passes??1),workers:Number(v.workers??Math.min(4,availableParallelism()))})
}
