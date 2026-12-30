// Independent native replay through the planner's existing Rapier adapter.
import {readFileSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {snapshot,batch} from './scene_snapshot.mjs'

await initPhysics()
const {world,plans}=JSON.parse(readFileSync(0,'utf8'))
for(const a of Object.values(world.meshes)){
  a.vertices=Buffer.from(new Float32Array(a.vertices).buffer).toString('base64')
  a.indices=Buffer.from(new Uint32Array(a.indices).buffer).toString('base64')
}
const reset=world.bodies.filter(b=>b.dynamic).map(b=>({...b,rot:[0,0,0]}))
const profile={}
const rows=batch(snapshot(world,profile),{reset,seconds:1,plans},profile)
process.stdout.write(JSON.stringify(rows.map(row=>row.frames.map(frame=>frame[0]))))
