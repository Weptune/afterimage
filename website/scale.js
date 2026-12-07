"use strict";
const data = window.afterimageScale;
const el = id => document.getElementById(id);
const recipients = 2*data.pairs.length;
const [h,w] = data.config.shape;
data.pairs.forEach((p,i) => el("pair").add(new Option(p.seed,i)));
for(const m of data.models){
  const tr=document.createElement("tr");
  const keep=m.summary.keep;
  [m.name==="gru"?"Original GRU":m.name==="rgb-geometry"?"RGB memory + known camera geometry":"Initialization "+m.name.slice(5),
   ...keep.own.map(x=>Math.round(x*recipients)+"/"+recipients),keep.mse[0].toFixed(5)]
    .forEach(x=>{const td=document.createElement("td");td.textContent=x;tr.append(td);});
  el("summary").append(tr);
}
for(const label of ["World A","World B"]){
  const title=document.createElement("h2");title.textContent=label;
  const strip=document.createElement("div");strip.className="grid";
  for(const text of ["Shared anchor","Actual target","Blind forecast"]){
    const fig=document.createElement("figure"),cap=document.createElement("figcaption"),c=document.createElement("canvas");
    cap.textContent=text;c.width=w;c.height=h;c.setAttribute("aria-label",label+" "+text);
    fig.append(cap,c);strip.append(fig);
  }
  el("lanes").append(title,strip);
}
let activeRow=-1, sprite;
function draw(){
  const idx=Number(el("pair").value), row=data.pairs[idx], q=el("query").selectedIndex, method=el("method").value;
  if(activeRow!==idx){
    activeRow=idx;sprite=new Image();sprite.onload=draw;sprite.src="data:image/png;base64,"+row.sprite;
  }
  const direction=row.sign>0?"right":"left", degrees=(row.depth-1+q)*15;
  el("path").textContent="Map "+row.seed+" · Look "+direction+" · "+row.waits+" observed waits · Blind target "+degrees+"° "+direction;
  if(!sprite.complete||!sprite.naturalWidth)return;
  document.querySelectorAll(".grid").forEach((lane,side)=>{
    lane.querySelectorAll("canvas").forEach((c,i)=>{
      const col=data.columns.indexOf(["anchor","truth",method][i]);
      c.getContext("2d").drawImage(sprite,col*w,(q*2+side)*h,w,h,0,0,w,h);
    });
  });
  const scores=row.scores[method];
  el("error").textContent=["A","B"].map((l,i)=>l+" · MSE "+scores.mse[i][q].toFixed(5)+" · "+
    (scores.own[i][q]?"closer to its own wall":scores.donor[i][q]?"closer to the other wall":"tied")).join("     |     ");
}
el("hard").onclick=()=>{
  const q=el("query").selectedIndex,m=el("method").value;
  const avg=p=>(p.scores[m].mse[0][q]+p.scores[m].mse[1][q])/2;
  el("pair").selectedIndex=data.pairs.reduce((best,p,i)=>avg(p)>avg(data.pairs[best])?i:best,0);draw();
};
document.querySelectorAll("select").forEach(x=>x.onchange=draw);draw();
