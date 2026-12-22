// Talk to the launch preview worker without a browser or HTTP server.
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'

export function connect(){
  const cwd=fileURLToPath(new URL('../../../',import.meta.url))
  const local=cwd+'.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python')
  const python=process.env.AFTERIMAGE_PYTHON||(existsSync(local)?local:'python3')
  const child=spawn(python,['-B','-u','-m','afterimage_wm.launch_service'],{cwd,windowsHide:true,stdio:['pipe','pipe','inherit']})
  const waiting=[]
  createInterface({input:child.stdout}).on('line',line=>waiting.shift()?.(JSON.parse(line)))
  child.on('exit',()=>{while(waiting.length)waiting.shift()({error:'Preview worker stopped.'})})
  return {close:()=>child.stdin.end(),send:async body=>{
    const reply=await new Promise(resolve=>{
      waiting.push(resolve)
      child.stdin.write(JSON.stringify(body)+'\n')
    })
    if(reply.error)throw Error(reply.error)
    return reply
  }}
}
