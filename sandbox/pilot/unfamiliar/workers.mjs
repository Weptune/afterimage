import { Worker,isMainThread,parentPort,workerData } from 'node:worker_threads'
import { availableParallelism } from 'node:os'

// Limit parallel WASM worlds on consumer machines. A failed worker invalidates the build.
export async function acrossWorlds(url,sources,build,report,limit=5){
  if(!isMainThread){
    parentPort.postMessage(await build(workerData))
    return
  }
  const queue=[...sources],results=[]
  async function worker(){
    while(queue.length){
      const source=queue.shift()
      const result=await new Promise((resolve,reject)=>{
        const w=new Worker(new URL(url),{workerData:source})
        w.once('message',resolve)
        w.once('error',reject)
        w.once('exit',code=>reject(Error(source.id+' worker exited before reporting ('+code+')')))
      })
      results.push(report(source,result))
    }
  }
  await Promise.all(Array.from({length:Math.min(limit,availableParallelism())},worker))
  return results.sort((a,b)=>a.id.localeCompare(b.id))
}
