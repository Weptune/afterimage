// Verify all materialized prefixes, including rotated rosters and repeated pushes.
// Only manifests and byte hashes are needed. No decoding of evaluation answers.
import assert from 'node:assert/strict'
import {existsSync,readdirSync,readFileSync,writeFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import {root,signature,read,hash} from './build.mjs'
import {version,layout,blockSize,worlds,matrix,roster,slots,testCases} from './design.mjs'

export function inventory(out=root){
  const code=signature(),plan=matrix()
  assert.deepEqual(read(join(out,'matrix.json')),plan)
  const geometries=new Map(),sources=new Map(),banks={},present=new Map()
  for(const split of ['train','valid','pilot','test']){
    const parent=join(out,split)
    if(!existsSync(parent))continue
    const fitting=split==='train'||split==='valid'
    const size=fitting?blockSize:worlds.base.length+worlds.novel.length
    for(const item of readdirSync(parent,{withFileTypes:true})){
      if(!item.isDirectory())continue
      const bank=item.name,dir=join(parent,bank)
      const {config,blocks}=read(join(dir,'manifest.json'))
      const {d,p}=config
      assert.equal(bank,fitting?'d'+d+'p'+p:'shared')
      assert.deepEqual(config,{version,split,bank,size,code,...(fitting?{d,p,laws:roster(d,p),slots}:{})})
      const label=split+'/'+bank
      const summary=banks[label]={blocks:0,layouts:0,pairs:0,bytes:0}
      present.set(label,new Set(Object.keys(blocks)))
      for(const [key,block] of Object.entries(blocks)){
        const match=/^b(0|[1-9]\d*)-r(0|[1-9]\d*)$/.exec(key)
        assert(match&&key===block.key)
        const b=Number(match[1]),pass=Number(match[2])
        assert(split==='train'||pass===0)
        if(b)assert(blocks['b'+(b-1)+'-r'+pass])
        if(pass)assert(blocks['b'+b+'-r'+(pass-1)])
        assert.equal(block.geometry.length,size)
        assert.equal(block.pairs,size*(fitting?slots:testCases(split,0).length))
        for(const [j,h] of block.geometry.entries()){
          const {source}=layout(split,b*size+j)
          assert.match(h,/^[0-9a-f]{64}$/)
          if(sources.has(source))assert.equal(sources.get(source),h,'Geometry changed across banks or passes')
          if(geometries.has(h))assert.equal(geometries.get(h),source,'Repeated geometry across layouts or splits')
          sources.set(source,h)
          geometries.set(h,source)
        }
        const files=fitting?['examples/'+key+'.jsonl.gz']:
          ['public/'+key+'.worlds.gz','public/'+key+'.requests.gz','private/'+key+'.answers.gz']
        assert.deepEqual(Object.keys(block.files).sort(),files.sort())
        for(const file of files){
          const data=readFileSync(join(dir,file)),info=block.files[file]
          assert.equal(hash(data),info.sha256,label+'/'+file)
          assert.equal(data.length,info.bytes)
          summary.bytes+=data.length
        }
        summary.blocks++
        if(!pass)summary.layouts+=size
        summary.pairs+=block.pairs
      }
    }
  }
  const ready=plan.jobs.filter(({bank,layouts,passes})=>{
    const train=present.get('train/'+bank)
    if(!train||!present.get('valid/'+bank)?.has('b0-r0'))return false
    for(let r=0;r<passes;r++)for(let b=0;b<layouts/blockSize;b++){
      if(!train.has('b'+b+'-r'+r))return false
    }
    return true
  })
  return {version,code,banks,distinctGeometry:sources.size,planned:plan.jobs.length,
    withFittingData:ready.length,availablePrefixes:[...new Set(ready.map(j=>j.bank+'/'+j.layouts+'x'+j.passes))]}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values}=parseArgs({options:{out:{type:'string'},report:{type:'string'}}})
  const result=inventory(values.out)
  console.table(result.banks)
  console.log(result.distinctGeometry,'distinct meshes.',result.withFittingData,'of',result.planned,'jobs have fitting data.')
  if(values.report)writeFileSync(values.report,JSON.stringify(result,null,2)+'\n')
}
