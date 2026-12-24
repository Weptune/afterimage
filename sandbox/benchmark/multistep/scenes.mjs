// Ten small development worlds for ordered pushes. Eight should be possible and two are not.
// They were written alongside the search, so scores here are development results, not a held-out test.
import {make} from '../../src/world.js'
import {tryWriteLocalScene} from '../../src/scene-writers.js'
import {compileScene} from '../../src/scene-ir.js'
import {compileScenario} from '../../src/scenario.js'

const stone={friction:.7,bounce:.1,dynamic:false}
const box=(name,pos,size,o={})=>make('Box',pos,{name,size,color:'#69788c',...stone,...o})
// A wall from (x0,z0) to (x1,z1) along one axis.
const wall=(name,x0,z0,x1,z1,h=1.6)=>box(name,[(x0+x1)/2,h/2,(z0+z1)/2],[Math.abs(x1-x0)+.2,h,Math.abs(z1-z0)+.2])
const lid=(x0,z0,x1,z1,y=1.7)=>box('Roof',[(x0+x1)/2,y,(z0+z1)/2],[x1-x0+.4,.2,z1-z0+.4],{color:'#c3d5ff'})
const ball=(pos,o={})=>make('Ball',pos,{name:'Ball',size:[.7,.7,.7],mass:1.5,bounce:.15,friction:.6,dynamic:true,...o})
const puck=(pos,o={})=>make('Box',pos,{name:'Puck',size:[.6,.4,.6],mass:1.5,bounce:.02,friction:.6,dynamic:true,color:'#ff783d',...o})
const goalBox=(name,pos,size=[.5,.9,.9])=>box(name,pos,size,{color:'#f0bb42'})
const world=(name,items,systems)=>({name,gravity:9.81,floor:true,items,...(systems?{systems}:{})})

function maze(){
  // The maze the app already writes, unchanged.
  const c=compileScene(tryWriteLocalScene('a ball in a maze with a target').spec)
  return {world:c.world,actor:c.actor,goal:c.goal}
}
// Two corners under a roof. One launch has to bounce round both.
function bends(){
  return {goal:'Hit Goal',world:world('Two bends',[
    ball([-4,.36,-3]),goalBox('Goal',[4.2,.45,3]),
    wall('Outer north',-5,-4,1,-4),wall('Outer west',-5,-4,-5,-2),wall('Inner west',-5,-2,-1,-2),wall('Mid west',-1,-2,-1,4),
    wall('Mid east',1,-4,1,2),wall('Inner east',1,2,5,2),wall('Outer south',-1,4,5,4),wall('Outer east',5,2,5,4),
    lid(-5,-4,1,-2),lid(-1,-2,1,2),lid(-1,2,5,4)])}
}
// The goal is just behind the start wall, and a guard patrols the far turn.
function guard(){
  const g=box('Guard',[3.8,.4,0],[.5,.8,.5],{dynamic:true,mass:20,friction:.1,color:'#ef5768'})
  return {goal:'Hit Goal without touching Guard',world:world('U turn with a guard',[
    ball([-3.6,.36,-1.4]),goalBox('Goal',[-4,.45,1.4]),g,
    wall('North',-5,-2.4,5,-2.4),wall('South',-5,2.4,5,2.4),wall('West',-5,-2.4,-5,2.4),wall('East',5,-2.4,5,2.4),
    wall('Divider',-5,0,2.4,0),lid(-5,-2.4,5,2.4)],
    {joints:[],fields:[],agents:[{id:'patrol',type:'patrol',body:g.id,axis:2,origin:0,amplitude:.9,frequency:.25,phase:0,limit:60}]})}
}
// Press the button in one alcove, then come back out and reach the exit in another. This one may use five.
function button(){
  return {maxPushes:5,goal:'Hit Button then hit Exit',world:world('Button, then exit',[
    ball([0,.36,-2.6]),goalBox('Button',[-3.8,.45,1.6],[.5,.9,.9]),goalBox('Exit',[3.8,.45,1.6],[.5,.9,.9]),
    wall('North',-4.4,-3.6,4.4,-3.6),wall('South',-4.4,2.6,4.4,2.6),wall('West',-4.4,-3.6,-4.4,2.6),wall('East',4.4,-3.6,4.4,2.6),
    wall('Shield west',-4.4,.3,-1.8,.3),wall('Shield east',1.8,.3,4.4,.3),wall('Middle',0,-.8,0,2.6),
    lid(-4.4,-3.6,4.4,2.6)])}
}
// A step, then a shelf. A low canopy stops a single lob from the ground.
function shelf(){
  return {goal:'Finish on Shelf',world:world('Step up to a shelf',[
    puck([-3.4,.21,0]),
    box('Step',[-.2,.45,0],[2.4,.9,4.8]),box('Shelf',[2.2,1.25,-1.8],[2.2,2.5,1.6],{color:'#f0bb42'}),
    box('Back wall',[1.2,2,.5],[.2,4,3]),box('Canopy',[-2.2,1.9,-.2],[4,.2,5]),
    wall('North',-4.2,-2.8,3.4,-2.8,4),wall('South',-4.2,2.4,3.4,2.4,4),wall('West',-4.2,-2.8,-4.2,2.4,4),wall('East',3.4,-2.8,3.4,2.4,4)])}
}
// Slide round a corner and end close to a marker.
function park(){
  return {goal:'Finish within 0.6 m of Marker',world:world('Park round the corner',[
    puck([-3.5,.21,-3]),box('Marker',[3,.05,3.2],[.5,.1,.5],{color:'#f0bb42'}),
    wall('North',-4.5,-4,4,-4),wall('West',-4.5,-4,-4.5,-2),wall('Inner north',-4.5,-2,2,-2),wall('Inner east',2,-2,2,4.2),
    wall('East',4,-4,4,4.2),wall('South',2,4.2,4,4.2),lid(-4.5,-4,4,-2),lid(2,-2,4,4.2)])}
}
// Three targets in three separate bays.
function bays(){
  return {goal:'Hit all targets',world:world('Three bays',[
    ball([0,.36,0]),goalBox('Target 1',[-4,.45,0],[.4,.9,.9]),goalBox('Target 2',[4,.45,0],[.4,.9,.9]),goalBox('Target 3',[0,.45,-4],[.9,.9,.4]),
    wall('Bay 1 north',-4.4,-.9,-1.6,-.9),wall('Bay 1 south',-4.4,.9,-1.6,.9),wall('Bay 2 north',1.6,-.9,4.4,-.9),wall('Bay 2 south',1.6,.9,4.4,.9),
    wall('Bay 3 west',-.9,-4.4,-.9,-1.6),wall('Bay 3 east',.9,-4.4,.9,-1.6),
    wall('Back 1',-4.4,-.9,-4.4,.9),wall('Back 2',4.4,-.9,4.4,.9),wall('Back 3',-.9,-4.4,.9,-4.4),
    wall('South',-1.6,1.6,1.6,1.6),wall('South west',-1.6,.9,-1.6,1.6),wall('South east',1.6,.9,1.6,1.6),
    wall('Corner west',-1.6,-1.6,-.9,-1.6),wall('Corner east',.9,-1.6,1.6,-1.6),wall('Corner west 2',-1.6,-1.6,-1.6,-.9),wall('Corner east 2',1.6,-1.6,1.6,-.9),
    lid(-4.4,-4.4,4.4,1.6)])}
}
// A heavy hinged gate across the way, a headwind behind it, then a corner.
function gate(){
  const post=box('Gate post',[-.4,.75,-1.86],[.2,1.5,.2]),door=box('Gate',[-.4,.75,-.9],[.12,1.4,1.7],{dynamic:true,mass:3,friction:.2,color:'#26b5ac'})
  return {goal:'Hit Goal',world:world('Gate and headwind',[
    ball([-3.4,.36,-1],{mass:2.5}),goalBox('Goal',[4.6,.45,3]),post,door,
    wall('North',-4.4,-2,5.4,-2),wall('West',-4.4,-2,-4.4,.1),wall('Inner',-4.4,.1,3,.1),wall('East',5.4,-2,5.4,4),wall('Inner east',3,.1,3,4),wall('South',3,4,5.4,4),
    lid(-4.4,-2,5.4,.1),lid(3,.1,5.4,4)],
    {joints:[{id:'hinge',type:'hinge',a:post.id,b:door.id,anchorA:[0,0,.11],anchorB:[0,0,-.85],axis:[0,1,0]}],
      fields:[{id:'wind',type:'acceleration',enabled:true,center:[1.6,.8,-.95],size:[3,1.6,2.1],acceleration:[-3,0,0]}],agents:[]})}
}
// The only way in is 50 cm wide. The ball is 70 cm wide.
function narrow(){
  return {possible:false,goal:'Hit Goal',world:world('Door too narrow',[
    ball([-3,.36,0]),goalBox('Goal',[2,.45,0]),
    wall('Front left',0,-2,0,-.35),wall('Front right',0,.35,0,2),wall('Left',0,-2,4,-2),wall('Right',0,2,4,2),wall('Back',4,-2,4,2),lid(0,-2,4,2)])}
}
// At 5 m/s along and 4 m/s up, three pushes add at most 3 x 6.4^2 / 2g = 6.3 m of height. The tower is 8 m.
function tower(){
  return {possible:false,goal:'Finish on Tower',limits:{max:5,down:-2,up:4},world:world('Tower too high',[
    ball([-3,.36,0]),box('Tower',[1,4,0],[2,8,2],{color:'#f0bb42'})])}
}

export const scenes=[['maze',maze],['bends',bends],['guard',guard],['button',button],['shelf',shelf],['park',park],
  ['bays',bays],['gate',gate],['narrow',narrow],['tower',tower]].map(([id,build])=>({id,build(){
    const s=build(),actor=s.actor??0
    const {goal,lines}=compileScenario(s.goal,{engine:'rapier',world:s.world,actor})
    return {id,possible:s.possible??true,text:s.goal,world:s.world,goal,lines,limits:s.limits,maxPushes:s.maxPushes??3}
  }}))
