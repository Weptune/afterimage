// Development worlds for "What should I change?". Each entry is a scene that works,
// a known change that breaks it, and so at least one known way back.
const part=(id,kind,name,pos,size,more={})=>({id,kind,name,pos,size,rot:[0,0,0],vel:[0,0,0],color:'#426cf4',dynamic:false,mass:1,friction:.5,bounce:.1,...more})
const ball=(pos,d=.4,more={})=>part('ball','Ball','Ball',pos,[d,d,d],{dynamic:true,mass:1,bounce:.4,color:'#ff783d',...more})
const world=(name,items,more={})=>({name,gravity:9.81,floor:true,items,...more})
const bucket=(x,z=0,s=1.2,h=.7)=>[
  part('bk1','Box','Bucket wall 1',[x-s/2,h/2,z],[.1,h,s+.1]),part('bk2','Box','Bucket wall 2',[x+s/2,h/2,z],[.1,h,s+.1]),
  part('bk3','Box','Bucket wall 3',[x,h/2,z-s/2],[s-.1,h,.1]),part('bk4','Box','Bucket wall 4',[x,h/2,z+s/2],[s-.1,h,.1])]
const target=(pos,size=[.4,.8,.8])=>part('target','Box','Target',pos,size,{color:'#26b5ac'})
const decoy=(x,z)=>part('planter','Box','Planter',[x,.3,z],[.6,.6,.6])

const scenes={
  bank:()=>({goal:'Hit Target',vel:[8,0,0],seconds:3,world:world('Bank shot',[ball([-3,.21,0]),
    part('board','Box','Board',[1,.5,0],[1.4,1,.12],{rot:[0,-45,0],bounce:.6}),target([2,.4,3.4],[.7,.8,.4]),decoy(-1,-2)])}),
  kicker:()=>({goal:'Finish inside bucket',vel:[8.2,0,0],seconds:4,world:world('Ramp into a bucket',[ball([-4,.21,0],.4,{bounce:.05}),
    part('ramp','Ramp','Ramp',[0,.35,0],[1.8,.7,1.4],{rot:[0,180,0],friction:.2}),...bucket(2.85,0,1.2,.5),decoy(-2,1.8)])}),
  pins:()=>({goal:'Knock over all the dominoes',vel:[2.1,0,0],seconds:4,world:world('Domino row',[ball([-3,.26,0],.5,{mass:2}),
    ...[0,1,2,3].map(k=>part('d'+k,'Domino','Domino '+(k+1),[k*.55,.451,0],[.16,.9,.5],{dynamic:true,mass:2.5})),
    part('crate','Box','Crate',[-1.4,.301,1],[.6,.6,.6],{dynamic:true,mass:6})])}),
  wall:()=>({goal:'Hit Target without touching Wall',vel:[6,6,0],seconds:3,world:world('Over the wall',[ball([-3,.21,0]),
    part('wall','Box','Wall',[-.6,.7,0],[.2,1.4,2.4]),target([4.1,.7,0],[.5,1.4,1.4]),decoy(1,-2)])}),
  slide:()=>({goal:'Finish within 60 cm of Marker',vel:[5,0,0],seconds:4,world:world('Slide to a stop',[
    part('puck','Box','Puck',[-3,.181,0],[.5,.2,.5],{dynamic:true,mass:2,friction:.3}),
    part('mat','Box','Mat',[0,.04,0],[8,.08,1.6],{friction:.3}),part('marker','Cylinder','Marker',[1.3,.4,.42],[.2,.6,.2]),decoy(1,-2)],{}),actor:0}),
  bounce:()=>({goal:'Hit Target',vel:[2.6,0,0],seconds:3,world:world('Trampoline',[ball([-3,2.6,0],.4,{bounce:.8}),
    part('ledge','Box','Ledge',[-3.1,1.15,0],[.8,2.3,.8]),part('pad','Box','Pad',[-1.2,.1,0],[1.2,.2,1.2],{bounce:.9}),
    target([.75,1.25,0],[.3,.8,1])])}),
  relay:()=>({goal:'Move Vase by at least 30 cm',vel:[6,0,0],seconds:3,world:world('Block into a vase',[ball([-3,.31,0],.6,{mass:2}),
    part('block','Box','Block',[-.5,.301,0],[.6,.6,.6],{dynamic:true,mass:1.2,friction:.25}),
    part('vase','Cylinder','Vase',[.8,.351,0],[.4,.7,.4],{dynamic:true,mass:.6,friction:.4})])}),
  lob:()=>({goal:'Hit Target',vel:[5,6,0],seconds:3,world:world('Long lob',[ball([-3,.21,0]),
    target([3.1,1,0],[.4,.9,.9]),part('post','Box','Post',[3.1,.27,0],[.2,.54,.2]),decoy(0,2)])}),
  gusty:()=>({goal:'Hit Target',vel:[6,5,0],seconds:3,world:world('Throw in the wind',[ball([-3,.21,0]),target([3,.6,1.4],[.4,1.2,.8]),decoy(-1,-2)],
    {systems:{joints:[],agents:[],fields:[{id:'gust',type:'acceleration',enabled:true,name:'Wind',center:[0,2,0],size:[30,8,30],acceleration:[0,0,2.8]}]}})}),
  gate:()=>({goal:'Hit Target',vel:[7,0,0],seconds:3,world:world('Between two posts',[ball([-3,.21,0]),
    part('left_post','Box','Left post',[0,.5,-.6],[.4,1,.7]),part('right_post','Box','Right post',[0,.5,.6],[.4,1,.7]),target([3,.4,0])])}),
  plate:()=>({goal:'Finish inside bucket',vel:[4,3,0],seconds:4,world:world('Off a plate',[ball([-2.6,1.2,0],.35,{bounce:.35}),
    part('stand','Box','Stand',[-2.6,.5,0],[.5,1,.5]),part('plate','Box','Plate',[.1,1.25,0],[.12,1.2,1.4],{bounce:.4}),...bucket(-.65,0,1.3,.5)])}),
  chute:()=>({goal:'Hit Target',vel:[2,0,0],seconds:4,world:world('Down the chute',[ball([-2.6,1.5,0],.3,{bounce:.1}),
    part('table','Box','Table',[-2.9,.65,0],[1.2,1.3,1]),part('chute','Ramp','Chute',[-1,.5,0],[2.4,1,1.2],{friction:.1}),
    part('rail','Box','Rail',[1.8,.25,-.7],[2.4,.5,.15]),target([3.4,.4,0],[.4,.8,.7])])}),
}
const at=(w,id)=>w.items.find(o=>o.id===id)
const move=(id,x,z=0,y=0)=>({known:{part:id,kind:'move',by:[x,y,z]},cost:Math.hypot(x,y,z),edit(w){const o=at(w,id);o.pos=[o.pos[0]+x,o.pos[1]+y,o.pos[2]+z]}})
const turn=(id,a,axis=1)=>({known:{part:id,kind:axis===1?'turn':'tilt',by:a},cost:Math.abs(a)/45,edit(w){at(w,id).rot[axis]+=a}})
const mass=(id,f)=>({known:{part:id,kind:'mass',times:f},cost:Math.abs(Math.log2(f)),edit(w){at(w,id).mass*=f}})
const surface=(id,key,v)=>({known:{part:id,kind:key,to:v},cost:null,edit(w){this.cost=Math.abs(at(w,id)[key]-v)/.5;at(w,id)[key]=v}})
// Height changes keep the foot of the part on the ground.
const tall=(id,f)=>({known:{part:id,kind:'height',times:f},cost:Math.abs(Math.log2(f)),edit(w){const o=at(w,id),h=o.size[1];o.size[1]*=f;o.pos[1]+=(o.size[1]-h)/2}})
const gravity=g=>({known:{kind:'gravity',to:g},cost:.5+Math.abs(Math.log2(g/9.81)),edit(w){w.gravity=g}})
const wind=(x,z)=>({known:{kind:'wind',to:[x,z]},cost:null,edit(w){const a=w.systems.fields[0].acceleration;this.cost=.5+Math.hypot(a[0]-x,a[2]-z)/5;w.systems.fields[0].acceleration=[x,0,z]}})
const both=(a,b)=>({known:{both:[a.known,b.known]},cost:null,edit(w){a.edit(w);b.edit(w);this.cost=a.cost+b.cost+.25}})

const broken=[
  ['bank-moved','bank',move('board',-.8)],['bank-turned','bank',turn('board',14)],
  ['kicker-moved','kicker',move('ramp',0,1.1)],['kicker-low','kicker',tall('ramp',.45)],
  ['pins-light','pins',mass('ball',.27)],['pins-blocked','pins',move('crate',0,-.8)],
  ['wall-tall','wall',tall('wall',1.5)],['wall-late','wall',move('wall',-1.3)],
  ['slide-rough','slide',surface('mat','friction',.8)],['slide-slick','slide',surface('puck','friction',.05)],
  ['bounce-dead','bounce',surface('pad','bounce',.1)],['bounce-moved','bounce',move('pad',.1,1)],
  ['relay-heavy','relay',mass('block',3.8)],['relay-aside','relay',move('block',0,.5)],
  ['lob-heavy-air','lob',gravity(14)],['lob-floaty','lob',gravity(6.6)],
  ['gusty-calm','gusty',wind(0,.4)],['gusty-strong','gusty',wind(0,5.8)],
  ['gate-left','gate',move('left_post',0,.45)],['gate-right','gate',move('right_post',0,-.5)],
  ['plate-tilted','plate',turn('plate',24,2)],['plate-aside','plate',move('plate',0,1.1)],
  ['chute-aside','chute',move('chute',0,1)],['gate-both','gate',both(move('left_post',0,.3),move('right_post',0,-.3))],
]
const make=name=>{const s=scenes[name]();return {actor:0,...s}}
export const cases=broken.map(([id,scene,change])=>{
  const s=make(scene),good=structuredClone(s.world)
  change.edit(s.world)
  return {id,mode:'fix',...s,good,known:change.known,knownCost:change.cost}
})

// Nothing inside the allowed changes can work, by geometry or energy, not by trial.
const boxed=[target([2,.4,0],[.4,.8,.4]),part('b1','Box','Screen 1',[1.4,1,0],[.1,2,1.4]),part('b2','Box','Screen 2',[2.6,1,0],[.1,2,1.4]),
  part('b3','Box','Screen 3',[2,1,-.65],[1.1,2,.1]),part('b4','Box','Screen 4',[2,1,.65],[1.1,2,.1]),part('b5','Box','Lid',[2,2.05,0],[1.4,.1,1.4])]
export const hopeless=[
  {id:'boxed-in',why:'The target is sealed inside fixed walls and only materials may change.',goal:'Hit Target',vel:[7,3,0],seconds:3,
    world:world('Sealed target',[ball([-3,.21,0]),...boxed]),allow:{properties:['mass','friction','bounce']}},
  {id:'too-far',why:'3 m/s for 3 s covers at most about 9 m and the target is 40 m away. Gravity and wind are held.',goal:'Hit Target',vel:[3,0,0],seconds:3,
    world:world('Far target',[ball([-3,.21,0]),target([37,.5,0]),part('ramp','Ramp','Ramp',[0,.3,1],[1.4,.6,1]),decoy(1,-1)]),allow:{properties:['move','turn','size','mass','friction','bounce']}},
  {id:'too-high',why:'A 4 m/s launch cannot gain 5 m of height under normal gravity.',goal:'Rise 5 m',vel:[2,3.4,0],seconds:3,
    world:world('Too high',[ball([-3,.21,0]),part('board','Box','Board',[0,.5,0],[.2,1,2]),decoy(-1,2)]),allow:{properties:['move','turn','size','mass','friction','bounce']}},
  {id:'behind-wall',why:'A fixed wall taller than the throw spans the whole lane. Only the ball may change.',goal:'Hit Target',vel:[6,2,0],seconds:3,
    world:world('Behind a wall',[ball([-3,.21,0]),part('wall','Box','Wall',[0,3,0],[.3,6,60]),target([2,.5,0])]),allow:{parts:['Ball'],properties:['mass','friction','bounce']}},
  {id:'at-rest',why:'The ball is not launched and nothing touches it.',goal:'Hit Target',vel:[0,0,0],seconds:3,
    world:world('At rest',[ball([-3,.201,0]),target([1,.5,0]),decoy(-1,1)]),allow:{properties:['mass','friction','bounce']}},
  {id:'too-soon',why:'5 m/s cannot cover 5.6 m in half a second. Gravity and wind are held.',goal:'Hit Target within 0.5 seconds',vel:[5,0,0],seconds:2,
    world:world('Too soon',[ball([-3,.21,0]),target([3,.5,0]),part('ramp','Ramp','Ramp',[0,.3,1.2],[1.4,.6,1]),decoy(1,-1)]),allow:{properties:['move','turn','size','mass','friction','bounce']}},
].map(c=>({actor:0,mode:'fix',...c}))

// The two other modes have no single known answer. They report before and after.
export const others=[
  {...make('kicker'),id:'robust-kicker',mode:'robust'},{...make('bank'),id:'robust-bank',mode:'robust'},
  {...make('gate'),id:'robust-gate',mode:'robust'},{...make('wall'),id:'robust-wall',mode:'robust'},
  {...make('relay'),id:'prevent-relay',mode:'prevent'},{...make('pins'),id:'prevent-pins',mode:'prevent'},
  {...make('bank'),id:'prevent-bank',mode:'prevent'},{...make('chute'),id:'prevent-chute',mode:'prevent'},
]
export {make,scenes}
