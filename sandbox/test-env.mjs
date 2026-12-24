// Shared by the test suites. Every run gets its own port and output folder, so suites can run side by side.
import {spawn} from 'node:child_process'
import {mkdirSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {dirname,join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {chromium} from 'playwright'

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

// Wait limits assume a quiet computer. A busy or slow one can multiply them, which cannot turn a wrong answer into a pass.
const patience=Math.max(1,Number(process.env.AFTERIMAGE_TEST_PATIENCE)||1)

export async function openBrowser(){
  const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
  const open=browser.newPage.bind(browser)
  browser.newPage=async options=>{
    const page=await open(options),limit=page.setDefaultTimeout.bind(page)
    page.setDefaultTimeout=ms=>limit(ms*patience)
    page.setDefaultTimeout(30000)
    for(const name of ['waitForFunction','waitForSelector']){
      const wait=page[name].bind(page)
      page[name]=(...args)=>{
        const last=args.at(-1)
        if(last?.timeout)args[args.length-1]={...last,timeout:last.timeout*patience}
        return wait(...args)
      }
    }
    return page
  }
  return browser
}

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
