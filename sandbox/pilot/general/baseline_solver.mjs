// Native backend for nominal and inferred Rapier programs, with contact labels.
import {createInterface} from 'node:readline'
import {restore} from '../gen2/solver.mjs'
import {simulate} from './rapier.mjs'
let arena
for await(const line of createInterface({input:process.stdin})){
  const {world,plans,seconds,correction}=JSON.parse(line)
  if(world)arena=restore(world)
  const run=simulate(arena,{},seconds,false,correction)
  console.log(JSON.stringify(plans.map(plan=>run(plan,false))))
}
