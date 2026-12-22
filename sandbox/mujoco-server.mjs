import {spawn} from 'node:child_process'
import {randomUUID} from 'node:crypto'
import {createInterface} from 'node:readline'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import {existsSync} from 'node:fs'

const root=fileURLToPath(new URL('../',import.meta.url))
const defaultPy=join(root,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python')
const python=process.env.AFTERIMAGE_PYTHON||defaultPy
const sessions=new Map()

function create(){
  if(sessions.size>=4)throw Error('Close another MuJoCo view before importing.')
  if(!existsSync(python))throw Error('Missing Python environment. Install the native MuJoCo dependencies.')
  const id=randomUUID()
  const child=spawn(python,['-B','-u',join(root,'sandbox/mujoco_native/worker.py')],
    {cwd:root,windowsHide:true,stdio:['pipe','pipe','pipe'],env:{...process.env,PYTHONUTF8:'1'}})
  let pending,timer,diagnostic=''
  function stop(reason='Native session closed. Reopen the model.'){
    if(!sessions.delete(id))return
    clearTimeout(timer)
    pending?.reject(Error(reason))
    pending=null
    child.kill()
  }
  child.stderr.on('data',b=>diagnostic=(diagnostic+b).slice(-500))
  child.once('error',()=>stop('Could not start the MuJoCo worker.'))
  child.stdin.on('error',()=>stop())
  child.once('exit',()=>stop(diagnostic.includes('No module named')?'Install the Python mujoco package.':'MuJoCo worker stopped.'))
  createInterface({input:child.stdout}).on('line',line=>{
    if(!pending)return
    const reply=pending
    pending=null
    clearTimeout(timer)
    timer=setTimeout(stop,30*60*1000).unref()
    try{reply.resolve(JSON.parse(line))}
    catch{reply.reject(Error('Invalid response from MuJoCo.'));stop()}
  })
  function ask(q){
    if(pending)throw Error('Wait for the current simulation to finish.')
    clearTimeout(timer)
    return new Promise((resolve,reject)=>{
      pending={resolve,reject}
      timer=setTimeout(()=>stop('Native operation timed out. Reopen the model.'),60000)
      child.stdin.write(JSON.stringify(q)+'\n')
    })
  }
  const entry={ask,stop,id}
  sessions.set(id,entry)
  return entry
}
process.on('exit',()=>{for(const s of sessions.values())s.stop()})

export async function serveMuJoCo(req,res){
  const host=req.headers.host
  const send=(status,data)=>res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'}).end(JSON.stringify(data))
  if(!/^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host??'')||req.headers.origin!=='http://'+host||
    req.headers['x-afterimage']!=='mujoco'||req.method!=='POST'||req.headers['content-type']!=='application/json')
    return send(403,{error:'Native simulation is available only through the local sandbox.'})
  let created
  try{
    const chunks=[]
    let bytes=0
    for await(const c of req){
      bytes+=c.length
      if(bytes>88*1024**2)return send(413,{error:'Select less than 64 MiB of model files.'})
      chunks.push(c)
    }
    const q=JSON.parse(Buffer.concat(chunks).toString())
    const s=q.op==='open'?(created=create()):sessions.get(q.session)
    if(!s)return send(410,{error:'Session expired. Reopen the model.'})
    if(q.op==='close'){s.stop();return send(200,{closed:true})}
    const result=await s.ask(q)
    if(result.error){created?.stop();return send(422,result)}
    send(200,{...result,session:s.id})
  }catch(e){created?.stop();send(400,{error:e.message.slice(0,400)})}
}
