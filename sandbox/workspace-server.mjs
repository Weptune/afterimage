import {spawn} from 'node:child_process'
import {existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'

const cwd=fileURLToPath(new URL('../',import.meta.url))
const local=join(cwd,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python')
const python=process.env.AFTERIMAGE_PYTHON||(existsSync(local)?local:process.platform==='win32'?'python':'python3')

const MAX_QUEUE=16
const REQ_TIMEOUT_MS=30000

let worker=null
let buf=''
let nextId=1
let active=null
const queue=[]

function rejectAll(reason){
  if(active){
    clearTimeout(active.timer)
    active.reject(new Error(reason))
    active=null
  }
  while(queue.length){
    queue.shift().reject(new Error(reason))
  }
}

function killWorker(){
  if(worker){
    const w=worker
    worker=null
    try{w.kill()}catch{}
  }
  buf=''
}

function ensureWorker(){
  if(worker&&worker.exitCode===null&&!worker.killed)return worker
  buf=''
  const proc=spawn(python,['-B','-u','-m','afterimage_core.workspace_worker'],{cwd,windowsHide:true})
  worker=proc
  proc.stdout.on('data',chunk=>{
    buf+=chunk.toString('utf8')
    let nl
    while((nl=buf.indexOf('\n'))>=0){
      const line=buf.slice(0,nl).trim()
      buf=buf.slice(nl+1)
      if(!line||!active)continue
      try{
        const env=JSON.parse(line)
        if(env.__req_id===active.id){
          const cur=active
          active=null
          clearTimeout(cur.timer)
          cur.resolve(env.result)
          pump()
        }
      }catch(e){
        const cur=active
        active=null
        clearTimeout(cur.timer)
        cur.reject(new Error('Invalid JSON from workspace worker'))
        killWorker()
        pump()
      }
    }
  })
  proc.stderr.on('data',chunk=>console.error(chunk.toString()))
  proc.on('error',err=>{
    console.error('Workspace worker error:',err.message)
    if(worker===proc)worker=null
    rejectAll('Workspace needs Python with NumPy, PyTorch and MuJoCo. Set AFTERIMAGE_PYTHON and restart the server.')
  })
  proc.on('close',code=>{
    if(worker===proc)worker=null
    if(active){
      const cur=active
      active=null
      clearTimeout(cur.timer)
      cur.reject(new Error(code===0?'Workspace worker closed unexpectedly.':'Workspace worker exited ('+code+').'))
      pump()
    }
  })
  return proc
}

function pump(){
  if(active||!queue.length)return
  const item=queue.shift()
  const proc=ensureWorker()
  active=item
  item.timer=setTimeout(()=>{
    if(active===item){
      active=null
      killWorker()
      item.reject(new Error('Workspace request timed out after '+(REQ_TIMEOUT_MS/1000)+'s.'))
      pump()
    }
  },REQ_TIMEOUT_MS)
  try{
    proc.stdin.write(JSON.stringify({__req_id:item.id,payload:item.payload})+'\n')
  }catch(e){
    clearTimeout(item.timer)
    active=null
    killWorker()
    item.reject(new Error('Failed to send request to workspace worker.'))
    pump()
  }
}

export function shutdownWorkspaceWorker(){
  rejectAll('Server shutting down')
  killWorker()
}

process.once('exit',shutdownWorkspaceWorker)
process.once('SIGINT',()=>{shutdownWorkspaceWorker();process.exit(0)})
process.once('SIGTERM',()=>{shutdownWorkspaceWorker();process.exit(0)})

export async function serveWorkspace(req,res){
  const host=req.headers.host
  res.setHeader('Content-Type','application/json')
  res.setHeader('Cache-Control','no-store')
  const fail=(code,error)=>res.writeHead(code).end(JSON.stringify({error}))
  if(!['localhost','127.0.0.1'].includes(host?.split(':')[0])||req.headers.origin!=='http://'+host||
     req.headers['x-afterimage']!=='workspace')return fail(403,'Local sandbox only.')
  if(req.method!=='POST'||req.headers['content-type']!=='application/json')return fail(400,'Expected JSON.')
  let size=0
  const chunks=[]
  try{
    for await(const chunk of req){
      size+=chunk.length
      if(size>4*1024*1024)return fail(413,'Limit each workspace session to 4 MiB.')
      chunks.push(chunk)
    }
  }catch{return fail(400,'Incomplete request.')}
  let payload
  try{payload=JSON.parse(Buffer.concat(chunks).toString('utf8'))}
  catch{return fail(400,'Expected valid JSON body.')}
  if(queue.length>=MAX_QUEUE)return fail(503,'Workspace busy. Try again shortly.')
  const id=nextId++
  try{
    const result=await new Promise((resolve,reject)=>{
      queue.push({id,payload,resolve,reject,timer:null})
      pump()
    })
    if(!res.destroyed)res.end(JSON.stringify(result))
  }catch(err){
    if(!res.destroyed)fail(503,err.message||'Workspace unavailable.')
  }
}
