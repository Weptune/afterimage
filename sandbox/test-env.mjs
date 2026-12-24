// Shared by the test suites. Every run gets its own port and output folder, so suites can run side by side.
import {spawn} from 'node:child_process'
import {mkdirSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {dirname,join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'

const here=fileURLToPath(new URL('.',import.meta.url))
const folder=resolve(process.env.AFTERIMAGE_TEST_OUT||join(here,'test-output','run-'+process.pid))

// Path for a screenshot or report from this run.
export function out(name){
  const path=join(folder,name)
  mkdirSync(dirname(path),{recursive:true})
  return path
}

export const python=process.env.AFTERIMAGE_PYTHON||
  join(here,'..','.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python')

// Starts serve.mjs on a free port. Port 0 asks the system for one, so two runs cannot pick the same.
export async function startServer({port=0,env={}}={}){
  const server=spawn(process.execPath,[join(here,'serve.mjs')],
    {cwd:here,env:{...process.env,...env,PORT:String(port)},windowsHide:true,stdio:['ignore','pipe','inherit']})
  process.on('exit',()=>server.kill())
  const url=await new Promise((done,fail)=>{
    createInterface({input:server.stdout}).on('line',line=>{
      const found=line.match(/http:\/\/127\.0\.0\.1:\d+/)
      if(found)done(found[0])
    })
    server.once('error',fail)
    server.once('exit',code=>fail(Error('The test server stopped before it was ready (exit '+code+').')))
  })
  return {server,url}
}
