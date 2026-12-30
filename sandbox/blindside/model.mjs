// CPU inference for dense_small. Only the nominal trunk is cached at export.
const unpack = b64 => new Float32Array(Uint8Array.from(atob(b64), c => c.charCodeAt(0)).buffer)
const sample = (path,t) => {
  const f = (path.length-1)*t/23, i = Math.floor(f)
  return path[i].map((v,j)=>v+(path[Math.ceil(f)][j]-v)*(f-i))
}
function gelu(x) {
  // GELU via the Abramowitz & Stegun erf approximation
  const z = Math.abs(x)/Math.SQRT2, t = 1/(1+.3275911*z)
  const tail = (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z)
  return x*(x<0 ? tail/2 : 1-tail/2)
}
export function loadModel(data) {
  const scale = data.scale ?? 2.5
  const w = Object.fromEntries(Object.entries(data.weights).map(([k,v])=>[k,unpack(v)]))
  const cache = unpack(data.cache), p = unpack(data.nominal)
  const nominal = data.actions.map((_,i)=>Array.from({length:24},(_,j)=>Array.from(p.subarray(i*72+j*3,i*72+j*3+3))))
  function linear(name,x) {
    const W = w[name+'.weight'], y = w[name+'.bias'].slice()
    if (W.length!==x.length*y.length) throw Error('Wrong shape for '+name)
    for (let i=0,k=0; i<y.length;i++) {
      let v=y[i]
      for(let j=0;j<x.length;j++) v+=W[k++]*x[j]
      y[i]=v
    }
    return y
  }
  function norm(name,x) {
    const mean=x.reduce((a,b)=>a+b,0)/x.length
    const scale=Math.sqrt(x.reduce((a,b)=>a+(b-mean)**2,0)/x.length+1e-5)
    const W=w[name+'.weight'], b=w[name+'.bias']
    return x.map((v,i)=>(v-mean)/scale*W[i]+b[i])
  }
  function encode(path,i) {
    const x = new Float32Array(24*33)
    let prev=[0,0,0]
    for(let t=0;t<24;t++){
      const a=sample(data.refs[i],t), b=sample(path,t)
      const d=b.map((v,j)=>(v-a[j])/scale)
      x.set([...data.probes[i],...(data.probes[i].length===3?[0]:[]),...a,...b,...d,...d.map((v,j)=>v-prev[j]),t/23,...data.geo],t*33)
      prev=d
    }
    return norm('history_encoder.net.1',linear('history_encoder.net.0',x)).map(gelu)
  }
  // No target, hidden effect or outcomes of candidate actions enter this function.
  function revise(clips) {
    if (!clips.length || clips.length>4) throw Error('Expected one to four ordered observations')
    const embeddings = clips.map(encode)
    const ctx=embeddings[0].map((_,i)=>{
      const v=embeddings.map(e=>e[i])
      return (Math.max(...v)+v.reduce((a,b)=>a+b,0)/v.length)/2
    })
    const head='revision_head.', block=head+'res_block.'
    const gb=linear(head+'film',ctx)
    return nominal.map((row,i)=>{
      const h=cache.subarray(i*192,(i+1)*192).map((v,j)=>v*(1+.1*Math.tanh(gb[j]))+gb[192+j])
      const skip=linear(block+'fc2',linear(block+'fc1',norm(block+'norm',h)).map(gelu))
      const feat=linear(head+'pre_out.1',norm(head+'pre_out.0',h.map((v,j)=>v+skip[j]))).map(gelu)
      const delta=linear(head+'delta_out',feat)
      return row.map((point,t)=>point.map((v,j)=>v+scale*Math.tanh(delta[t*3+j])))
    })
  }
  return {nominal,revise}
}
export function distance(a,b){return Math.hypot(a[0]-b[0],a[2]-b[2])}
export function nearest(bank,goal) {
  return bank.reduce((best,row,id)=>distance(row.at(-1),goal)<distance(bank[best].at(-1),goal)?id:best,0)
}
