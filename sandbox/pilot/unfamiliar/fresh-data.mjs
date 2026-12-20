import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {root,hash} from './physics.mjs'

export const doc=new URL('../../../docs/evidence/afterimage-fresh-delivery/',import.meta.url)
export const dir=new URL('fresh-v1/',root)
export const read=(name,base=doc)=>JSON.parse(readFileSync(new URL(name,base)))
export function load(id){
  const lock=read('scenes.json').find(r=>r.id===id)
  const bytes=suffix=>readFileSync(new URL(id+'.'+suffix,dir))
  const v=bytes('vertices'),i=bytes('indices'),m=bytes('json')
  assert.equal(hash(v,i,m),lock.sha)
  const {position,friction,bounce,bodies}=JSON.parse(m)
  const mesh={position,friction,bounce,vertices:new Float32Array(v.buffer,v.byteOffset,v.length/4),
    indices:new Uint32Array(i.buffer,i.byteOffset,i.length/4)}
  assert.equal(hash(mesh.vertices,mesh.indices,JSON.stringify(position)),lock.geometry)
  return {mesh,bodies}
}
