import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import {existsSync} from 'node:fs'

const cwd=fileURLToPath(new URL('../',import.meta.url))
const python=join(cwd,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python')
let worker,pending
function stop(child=worker){
  if(!child||child!==worker)return
  worker=null
  child.kill()
  pending?.({error:'Local V2 worker stopped. Check the Python environment and GPU, then retry.'})
}
function launch(){
  const proc=spawn(python,['-B','-u','-m','afterimage_wm.gen2_live.service'],
    {cwd,windowsHide:true,stdio:['pipe','pipe','inherit']})
  worker=proc
  for(const event of ['exit','error'])proc.once(event,()=>stop(proc))
  proc.stdin.on('error',()=>stop(proc))
  createInterface({input:proc.stdout}).on('line',line=>{
    if(proc!==worker||!pending)return
    try{pending(JSON.parse(line))}catch{stop(proc)}
  })
}
process.on('exit',()=>stop())
export async function serveModel(req,res){
  const host=req.headers.host
  res.setHeader('Content-Type','application/json')
  res.setHeader('Cache-Control','no-store')
  const fail=(status,error)=>res.writeHead(status).end(JSON.stringify({error}))
  if(!['localhost','127.0.0.1'].includes(host?.split(':')[0])||
    req.headers.origin!=='http://'+host||req.headers['x-afterimage']!=='v2')return fail(403,'Local sandbox only.')
  if(req.method!=='POST'||req.headers['content-type']!=='application/json')return fail(400,'Expected a JSON POST.')
  if(!existsSync(python))return fail(503,'The local Python environment is missing.')
  try{
    const chunks=[]
    let size=0
    for await(const chunk of req){
      if((size+=chunk.length)>4*1024*1024)return fail(413,'V2 request exceeds 4 MiB.')
      chunks.push(chunk)
    }
    const q=JSON.parse(Buffer.concat(chunks).toString())
    if(!['status','predict','propose','scoreLaunches'].includes(q.op))return fail(400,'Unknown V2 operation.')
    if(pending)return fail(429,'V2 is busy. Retry in a moment.')
    if(!worker)launch()
    const result=await new Promise(resolve=>{
      const timer=setTimeout(()=>stop(),60000)
      pending=value=>{clearTimeout(timer);pending=null;resolve(value)}
      worker.stdin.write(JSON.stringify(q)+'\n')
    })
    res.writeHead(result.error?422:200).end(JSON.stringify(result))
  }catch{fail(400,'Invalid V2 request.')}
}
