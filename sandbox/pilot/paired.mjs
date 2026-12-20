const avg=a=>a.reduce((s,v)=>s+v,0)/a.length
const rnd=x=>Math.round(1000*x)/1000
const percentile=(sorted,p)=>sorted[Math.floor((sorted.length-1)*p)]
const sorted=l=>l.slice().sort((a,b)=>a-b)
const median=l=>percentile(sorted(l),.5)
function compare(data,a,b){
  const delta=data.map(d=>d[a].ms-d[b].ms)
  const mean=avg(delta)
  const both=data.filter(d=>d[a].solved&&d[b].solved)
  const aOnly=data.filter(d=>d[a].solved&&!d[b].solved).length
  const bOnly=data.filter(d=>!d[a].solved&&d[b].solved).length
  let prob=2**-(aOnly+bOnly),cumulative=prob
  for(let i=1;i<=Math.min(aOnly,bOnly);i++){
    prob*=(aOnly+bOnly-i+1)/i
    cumulative+=prob
  }
  let state=1827364
  const sample=[]
  for(let i=0;i<5000;i++){
    let sum=0
    for(let j=0;j<delta.length;j++){
      state=(Math.imul(state,1664525)+1013904223)>>>0
      sum+=delta[Math.floor(state/4294967296*delta.length)]
    }
    sample.push(sum/delta.length)
  }
  sample.sort((x,y)=>x-y)
  return {a,b,aOnly,bOnly,both:both.length,pSign:Math.min(1,Number((2*cumulative).toPrecision(4))),
    meanDeltaMs:rnd(mean),intervalMs:[rnd(percentile(sample,.025)),rnd(percentile(sample,.975))],
    commonSolvedDeltaMs:rnd(avg(both.map(d=>d[a].ms-d[b].ms))),
    faster:delta.filter(x=>x<0).length}
}
export {compare,avg,rnd,percentile,sorted,median}
