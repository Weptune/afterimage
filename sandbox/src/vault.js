import {make} from './world.js'

export const mission='Hit the gold block without touching the wall'
export function vault(){
  const items=[]
  function place(kind,name,pos,size,color,options){
    items.push(make(kind,pos,{id:'vault-'+items.length,name,color,size,...options}))
  }
  place('Ball','Ball',[-4.6,.444,0],[.88,.88,.88],'#fc4610',{mass:2.6,bounce:.14,friction:.42,vel:[7,0,0]})
  place('Box','Wall',[-.25,.88,0],[.46,1.76,3.65],'#353638',{dynamic:false,bounce:.14})
  place('Box','Gold block',[4.12,.35,0],[.92,.70,2.72],'#ffb01a',{mass:.56,bounce:.1,friction:.36})
  for(let i=0;i<4;i++)for(let j=-1;j<=1;j++){
    place('Box','Brick '+(items.length-2),[4.12,1.152+i*.9,j*.904],[.9,.9,.896],
      '#edece4',{mass:.21,friction:.5,bounce:.12})
  }
  return {name:'High arc',items,gravity:9.81,floor:true}
}

export const sweep={count:256,min:4.25,max:8.3,heading:0,spread:16,down:0,up:8.15,seconds:3}

function cascade(){
  const items=[make('Ball',[-5.35,.405,-.22],{name:'Ball',size:[.8,.8,.8],mass:1.2,
    bounce:.06,color:'#252628',vel:[3,0,3]})]
  const shades=['#a82113','#c82a10','#dd330f','#e9440c','#f0560a','#f36b09','#fa7c0d',
    '#fb9214','#ffab22','#ffbf35','#ffcd52','#ffda73','#ffdf92','#ffe5b3','#fff0d3']
  for(let i=0;i<15;i++){
    const a=i*Math.PI/7
    items.push(make('Domino',[-3.15+.52*i,.754,.88*Math.sin(a)],{
      name:'Domino '+(i+1),rot:[0,-Math.atan(.88*Math.PI/7/.52*Math.cos(a))*180/Math.PI,0],
      size:[.18,1.5,.87],color:shades[i],mass:.48,friction:.74,bounce:.02}))
  }
  return {name:'Chain reaction',items,gravity:9.81,floor:true}
}

function bank(){
  const ball=(name,x,z,color,vel=[0,0,0])=>make('Ball',[x,.342,z],
    {size:[.68,.68,.68],name,color,vel,bounce:.88,friction:.08})
  const rail=(name,x,z,w,d)=>make('Box',[x,.24,z],{name,size:[w,.48,d],color:'#185347',
    dynamic:false,bounce:.96,friction:.04})
  const items=[ball('Cue ball',-3.58,.92,'#fff9df',[6,0,0]),ball('Red ball',2.65,.15,'#c31d0b'),
    rail('Top rail',0,-2.47,10.8,.34),rail('Bottom rail',0,2.47,10.8,.34),
    rail('Left rail',-5.23,0,.34,4.6),rail('Right rail',5.23,0,.34,4.6),
    ball('Black ball',.1,.56,'#18181a')]
  return {name:'Bank shot',items,gravity:9.81,floor:true}
}

export const studies=[
  {id:'arc',create:vault,mission,sweep,examples:['Hit the wall','Hit brick 11 without touching the wall'],
    direction:[-.32,.44,1],height:1.84,distance:16.1},
  {id:'chain',create:cascade,mission:'Knock over all the dominoes',
    sweep:{...sweep,min:2.6,max:6.8,spread:36,up:3.2},examples:['Hit domino 1','Knock over 8 dominoes'],
    direction:[-.19,.64,1],height:.72,distance:13.9},
  {id:'bank',create:bank,mission:'Bounce off the top rail then hit the red ball',
    sweep:{...sweep,min:5.2,max:9,heading:-28,spread:30,up:0,seconds:2},
    examples:['Hit the black ball','Hit the red ball without touching the black ball'],
    direction:[-.09,2.05,1],height:.08,distance:16.2}
]
