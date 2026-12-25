// The worker bundle is embedded at build time. Even file:// loads need no server.
export class Pool {
  constructor(frozen,seconds,onBatch,onDone,onError,slot=null){
    this.slot=slot
    this.url=slot?.url||URL.createObjectURL(new Blob([__FUTURE_WORKER__],{type:'text/javascript'}))
    if(slot)slot.url=this.url
    this.workers=new Set()
    this.pending={frozen,seconds}
    this.onBatch=onBatch
    this.onDone=onDone
    this.onError=onError
    this.queue=[]
    this.batchSize=frozen.dynamic.length>40||frozen.bytes.length>1e6?1:4
    // Each worker holds a baseline snapshot, a live physics world and its own WASM heap.
    this.count=Math.max(1,Math.min(4,Math.floor((navigator.hardwareConcurrency||4)*.65),
      Math.floor(64*1024**2/frozen.bytes.length)))
    if(slot)this.count=1
  }
  create(){
    const w=this.slot?.idle||new Worker(this.url)
    if(this.slot)this.slot.idle=null
    this.workers.add(w)
    w.onerror=e=>{if(this.workers.has(w))this.onError(e.message||'Local worker failed to start.')}
    w.onmessage=({data})=>{
      if(!this.workers.has(w))return
      if(data.error)return this.onError(data.error)
      w.busy=false
      if(data.probes){
        // First-solution searches probe in small steps and keep their worker.
        if(!this.slot)this.remove(w)
        this.probed(data.probes)
        return
      }
      if(data.ordered){
        this.onOrder(data.ordered)
        return
      }
      if(data.results){
        this.onBatch(data.results)
        const won=this.slot&&data.results.some(r=>r.id!==0&&r.score.pass)
        if(won){
          this.preview=data.preview
          this.queue=[]
          this.left=0
        }else this.left-=data.results.length
        if(!this.left){
          const next=!won&&this.refine?.()
          if(next?.length){
            this.queue=next
            this.left=next.length
            for(const worker of this.workers)this.dispatch(worker)
          }else{
            this.onDone()
            for(const idle of this.workers)if(!idle.busy&&idle!==w)this.remove(idle)
          }
        }
      }else if(data.result){
        this.previewing=false
        if(data.result.id===this.current)this.onReplay(data.result)
      }
      this.dispatch(w)
    }
    w.postMessage(this.pending)
    return w
  }
  probe(actions,done){
    this.probed=done
    const w=[...this.workers].find(w=>!w.busy)||this.create()
    w.busy=true
    w.postMessage({probes:actions,first:!!this.slot})
  }
  // Ask the worker which launches look best next. setup is sent once.
  order(setup,rows,n=4){
    const w=[...this.workers].find(w=>!w.busy)||this.create()
    w.busy=true
    return new Promise(resolve=>{
      this.onOrder=resolve
      w.postMessage({order:{...(this.ordering?{}:setup),rows,n}})
      this.ordering=true
    })
  }
  run(actions,refine){
    this.refine=refine
    this.queue=actions.slice()
    this.left=actions.length
    for(const w of this.workers)this.dispatch(w)
    while(this.workers.size<this.count)this.dispatch(this.create())
  }
  // Start the reference while the main thread ranks the new launches.
  // One worker checks candidates in order and never dispatches speculative
  // simulations past the first passing change. Replay is counted separately.
  runFirst(velocity,makePlan,rows){
    if(!this.slot)throw Error('First-solution mode requires an adaptive worker.')
    const w=this.create()
    w.postMessage({reference:{id:0,vel:velocity}})
    const plan=makePlan()
    let round=0
    this.refine=()=>round<2?plan(++round,rows):null
    const actions=plan(0,[])
    this.left=actions.length
    this.queue=actions.slice(1)
    // The worker includes the reference in the first response.
    this.dispatch(w)
  }
  dispatch(w){
    if(!this.workers.has(w)||w.busy)return
    if(this.next&&!this.previewing){
      w.busy=this.previewing=true
      w.postMessage({replay:this.next})
      this.next=null
    }else if(this.queue.length){
      w.busy=true
      w.postMessage({batch:this.queue.splice(0,this.batchSize),first:!!this.slot})
    }
  }
  replay(row,callback){
    if(this.preview?.id===row.id){
      const result=this.preview
      this.preview=null
      callback(result)
      return
    }
    this.onReplay=callback
    this.current=row.id
    this.next={id:row.id,vel:row.vel}
    if(!this.workers.size)this.create()
    for(const w of this.workers)this.dispatch(w)
  }
  // Optional precision checks must never delay the batch or displace a queued replay.
  check(row,callback){
    this.stopCheck()
    const w=this.checker=new Worker(this.url)
    const finish=trials=>{
      if(this.checker!==w)return
      this.stopCheck()
      callback(trials)
    }
    w.onerror=()=>finish(null)
    w.onmessage=({data})=>finish(data.trials)
    const {id,vel,path,hits,moved,score,end}=row
    w.postMessage({...this.pending,sensitivity:{id,vel,path,hits,moved,score,end}})
  }
  stopCheck(){this.checker?.terminate();this.checker=null}
  remove(w){w.terminate();this.workers.delete(w)}
  cancel(){
    this.stopCheck()
    for(const w of this.workers)this.remove(w)
    this.queue=[]
    this.next=null
    this.left=0
    this.previewing=false
  }
  free(){
    if(this.slot&&!this.left&&!this.previewing){
      for(const w of this.workers)if(!w.busy){
        this.workers.delete(w)
        w.onmessage=w.onerror=null
        this.slot.idle=w
      }
    }
    this.cancel()
    if(!this.slot)URL.revokeObjectURL(this.url)
  }
}

export function releaseSlot(slot){
  slot.idle?.terminate()
  if(slot.url)URL.revokeObjectURL(slot.url)
  slot.idle=slot.url=null
}
