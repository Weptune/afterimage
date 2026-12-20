// Forward-only bridge from the live simulator. Keep experiment metadata and
// goals outside the physical input. Never pass a witness or a future pose.
import {initPhysics,Simulation,xyz} from '../src/physics.js'
import {createView} from '../src/world.js'
import {families,indices,problem} from './stages.mjs'
import {mkdirSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'

const shapes=['Ball','Box','Cylinder','Cone','Ramp']
export function readState(scene,sim){
  const bodies=scene.items.map(o=>{
    const b=sim.bodies.get(o.id),c=b.collider(0),q=b.rotation()
    const shape=o.box||o.kind==='Domino'?'Box':o.kind
    if(!shapes.includes(shape))throw Error('Requires mesh encoding or exact simulation: '+shape)
    const dyn=b.isDynamic()
    const inertia=dyn?xyz(b.principalInertia()):[0,0,0]
    const row=[...xyz(b.translation()),...xyz(b.linvel()),q.x,q.y,q.z,q.w,...xyz(b.angvel()),
      ...o.size,Number(dyn),dyn?b.invMass():0,c.friction(),c.restitution(),...inertia,...shapes.map(s=>Number(s===shape))]
    if(row.length!==28||!row.every(Number.isFinite))throw Error('Invalid state')
    return row
  })
  return {bodies,gravity:xyz(sim.world.gravity),floor:Number(scene.floor)}
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  await initPhysics()
  const cases=[]
  for(const family of families)for(const i of indices){
    const {scene,seed}=problem(family,i)
    const views=new Map(scene.items.map(o=>[o.id,createView(o,new Map())]))
    const sim=new Simulation(scene,new Map(),views)
    try{
      const state=readState(scene,sim)
      if(i===indices[0]){
        const b=sim.bodies.get(scene.items[0].id)
        b.setAngvel({x:1,y:-2,z:.5},true)
        b.setLinvel({x:1.5,y:2,z:-1},true)
        const observed=readState(scene,sim).bodies[0]
        if(observed[10]!==1||observed[11]!==-2||observed[3]!==1.5)throw Error('Stale motion')
      }
      cases.push({family,seed,state})
    }finally{
      sim.free()
      for(const view of views.values())view.traverse(m=>{m.geometry?.dispose();m.material?.dispose()})
    }
  }
  mkdirSync('test-output',{recursive:true})
  writeFileSync('test-output/world-model-states.json',JSON.stringify(cases))
  console.log(cases.length,'live states exported. Motion override checks passed.')
}
