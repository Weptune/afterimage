// Local loopback worker for the "What could be hidden here?" editor panel.
// Mirrors sandbox/screen-server.mjs security & serialization pattern.
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import {existsSync} from 'node:fs'

const root=fileURLToPath(new URL('../',import.meta.url))
const workdir=join(root,'sandbox','mujoco_native')
const defaultPy=join(root,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python')
const python=process.env.AFTERIMAGE_PYTHON||defaultPy
const limit=16*1024*1024
let worker,pending,last=Promise.resolve()

function stop(child=worker){
  if(!child||child!==worker)return
  worker=null
  child.kill()
  pending?.('{"error":"The hidden-mechanism worker stopped."}')
}
function launch(){
  const env={...process.env,OMP_NUM_THREADS:'1'}
  const proc=worker=spawn(python,['-B','-u','-m','hidden.editor_worker'],
    {cwd:workdir,env,windowsHide:true,stdio:['pipe','pipe','inherit']})
  for(const event of ['exit','error'])proc.once(event,()=>stop(proc))
  proc.stdin.on('error',()=>stop(proc))
  createInterface({input:proc.stdout}).on('line',line=>{if(proc===worker)pending?.(line)})
}
process.on('exit',()=>stop())
function ask(line){
  if(!worker)launch()
  return new Promise(resolve=>{
    const timer=setTimeout(()=>stop(),60000)
    pending=value=>{clearTimeout(timer);pending=null;resolve(value)}
    worker.stdin.write(line+'\n')
  })
}
export async function serveHidden(req,res){
  const host=req.headers.host
  res.setHeader('Content-Type','application/json')
  res.setHeader('Cache-Control','no-store')
  const fail=(status,error)=>res.writeHead(status).end(JSON.stringify({error}))
  if(!['localhost','127.0.0.1'].includes(host?.split(':')[0])||
    req.headers.origin!=='http://'+host||req.headers['x-afterimage']!=='hidden')return fail(403,'Local sandbox only.')
  if(req.method!=='POST'||req.headers['content-type']!=='application/json')return fail(400,'Expected a JSON POST.')
  if(!existsSync(python))return fail(503,'The local Python environment is missing.')
  try{
    const chunks=[]
    let size=0
    for await(const chunk of req){
      if((size+=chunk.length)>limit)return fail(413,'Request too large.')
      chunks.push(chunk)
    }
    const line=JSON.stringify(JSON.parse(Buffer.concat(chunks).toString()))
    let gone=false
    res.on('close',()=>{gone=true})
    const turn=last.then(()=>gone?null:ask(line))
    last=turn.catch(()=>{})
    const reply=await turn
    if(reply&&!gone)res.writeHead(reply.startsWith('{"error"')?422:200).end(reply)
  }catch{if(!res.headersSent)fail(400,'Invalid hidden-mechanism request.')}
}
