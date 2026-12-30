const mint='#6cf7cf', amber='#ffaf73', white='#f7fbff'
const lerp=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t)
function at(row,t){
  const f=t*(row.length-1)
  return lerp(row[Math.floor(f)],row[Math.ceil(f)],f%1)
}
export function render(canvas,s){
  const w=canvas.clientWidth,h=canvas.clientHeight
  if(!w||!h)return
  const ratio=Math.min(2,devicePixelRatio)
  if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio)
  }
  const c=canvas.getContext('2d')
  c.setTransform(ratio,0,0,ratio,0,0)
  const top=Math.max(7.45,s.goal[2]+.7,s.four?Math.max(...s.four.map(row=>row.at(-1)[2]))+.55:0)
  const sx=w/10.5, sy=h/(top+3.6)
  const x=sx*.97,y=sy*top
  s.view={x,y,sx,sy,top}
  const X=a=>x+a*sx,Y=a=>y-a*sy
  const pos=a=>[X(a[0]),Y(a[2])]
  function stroke(points,color,width=1,dash=[]){
    c.beginPath()
    for(const a of points)c.lineTo(...a)
    c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([])
  }
  function disc(a,b,r,fill,edge,lw=1,ry=r){
    c.beginPath();c.ellipse(a,b,r,ry,0,0,2*Math.PI)
    if(fill){c.fillStyle=fill;c.fill()}
    if(edge){c.strokeStyle=edge;c.lineWidth=lw;c.stroke()}
  }
  function text(str,a,b,col='#90a6b5',align='left',size=11){
    c.textAlign=align;c.fillStyle=col;c.font='500 '+size+'px Inter, sans-serif';c.fillText(str,a,b)
  }
  const bg=c.createRadialGradient(w*.46,h*.43,0,w*.46,h*.43,w*.78)
  bg.addColorStop(0,'#1c3542');bg.addColorStop(1,'#0b1219')
  c.fillStyle=bg;c.fillRect(0,0,w,h)
  for(let i=-1;i<10;i+=.25)stroke([[X(i),0],[X(i),h]],i%1?'#d0efff08':'#d0efff14')
  for(let i=-4;i<top;i+=.25)stroke([[0,Y(i)],[w,Y(i)]],i%1?'#d0efff08':'#d0efff14')
  for(let i=0;i<=9;i++){
    for(let j=-3;j<top;j++)disc(X(i),Y(j),1,'#bdd7e630')
    if(w>550||i%2===0)text(i+' m',X(i),h-11,'#8ea3b3','center',10)
  }
  function block(a,b,dx,dz){
    const l=X(a-dx/2),u=Y(b+dz/2),bw=sx*dx,bh=sy*dz
    c.save();c.shadowColor='#000a';c.shadowBlur=12;c.shadowOffsetY=9
    c.fillStyle='#455661';c.fillRect(l,u,bw,bh);c.restore()
    const fill=c.createLinearGradient(l,u,l,u+bh)
    fill.addColorStop(0,'#9fadb5');fill.addColorStop(1,'#697c8a')
    c.fillStyle=fill;c.fillRect(l,u-5,bw,bh)
    c.fillStyle='#c7d2d9';c.fillRect(l,u-5,bw,1.5)
    for(let i=6;i<bw;i+=15)stroke([[l+i,u-4],[l+i-4,u]],'#152b3860',2)
  }
  for(const o of s.data.scene.items.slice(1))block(o.pos[0],o.pos[2],o.size[0],o.size[2])
  const kind=s.anim?.kind,t=s.anim?.t??1
  const color=s.mode?mint:amber
  const mix=t*t*(3-2*t)
  const rowAt=i=>kind==='morph'?s.bank[i].map((p,j)=>lerp(s.from[i][j],p,mix)):s.bank[i]
  if(s.fan&&!s.audit){
    c.globalAlpha=kind==='probe'||kind==='verify'?.19:s.result?.32:1
    for(let i=0;i<s.bank.length;i++){
      const row=rowAt(i)
      stroke(row.map(pos),color+'24',.9)
      disc(...pos(row.at(-1)),w<600?1.4:2.45,color+'b0')
    }
    c.globalAlpha=1
  }
  function trail(row,col,dash=[],end=1,lw=2.5){
    const points=row.slice(0,Math.ceil(end*(row.length-1))).map(pos)
    points.push(pos(at(row,end)))
    c.save();c.shadowColor=col+'90';c.shadowBlur=7
    stroke(points,col,lw,dash);c.restore()
  }
  function puck(p,col){
    const [a,b]=pos(p),r=Math.max(7,sx*.16)
    c.save();c.shadowColor='#06090d';c.shadowBlur=10;c.shadowOffsetY=6
    disc(a,b+3,r,'#080d13',col,1,r*.8);c.restore()
    disc(a,b,r,col,white,1,r*.8);disc(a,b,r*.62,'#17212b',null,1,r*.48);disc(a,b,r*.2,col)
  }
  if(s.audit){
    s.bank.forEach((row,i)=>{
      const a=pos(row.at(-1)), b=pos(s.truth[i].at(-1))
      stroke([a,b],color+'88',1.4)
      disc(...a,3,color);disc(...b,3,'#101820',white)
    })
    if(s.focus!=null){
      const i=s.focus
      trail(s.bank[i],color,[6,4]);trail(s.truth[i],white)
      disc(...pos(s.bank[i].at(-1)),6,color)
      disc(...pos(s.truth[i].at(-1)),6,'#101820',white,2)
    }
    puck([0,0,0],white)
  } else if(kind==='probe'){
    if(s.fan)for(const r of s.clips)stroke(r.map(pos),'#abc4d077',1.5)
    const ref=s.data.refs[3]
    trail(ref,amber,[6,6]);trail(s.probe,white,[],t)
    puck(at(s.probe,t),white)
    text('EXPECTED',...offset(pos(ref.at(-1)),0,-10),amber,'center')
  } else {
    const [old,id]=s.ids
    if(!s.result){
      trail(s.nominal[old],amber,[6,6])
      if(s.mode)trail(rowAt(id),mint)
      puck([0,0,0],white)
      if(s.probe&&s.mode===4&&w>550){
        const a=pos(s.probe.at(-1)),b=pos(s.data.refs[3].at(-1))
        stroke([a,b],'#c0d2dd99',1,[2,4])
        disc(...a,3,white);disc(...b,3,null,white)
        text('Probe',a[0]+8,a[1]+4,'#c5d1db')
      }
    }else{
      for(let i=0;i<2;i++){
        const col=i?mint:amber, path=s.result[i].path
        trail(path,col,i?[]:[6,5],t)
        puck(at(path,t),col)
      }
    }
    const [a,b]=pos(s.goal),rx=s.radius*sx,ry=s.radius*sy
    disc(a,b,rx,'#ffffff0e',white,2,ry)
    disc(a,b,3,white)
    for(const sign of [-1,1]){
      stroke([[a+sign*(rx-5),b],[a+sign*(rx+6),b]],white,1.4)
      stroke([[a,b+sign*(ry-5)],[a,b+sign*(ry+6)]],white,1.4)
    }
    text('TARGET',a,b-ry-13,white,'center',10)
  }
}
function offset([x,y],dx,dy){return [x+dx,y+dy]}
