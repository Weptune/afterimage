import { createServer } from 'node:http'
import { existsSync, readFileSync } from 'node:fs'
import { serveModel } from './v2-server.mjs'
import { serveScreen } from './screen-server.mjs'
import { serveMuJoCo } from './mujoco-server.mjs'
import { serveHidden } from './hidden-server.mjs'
import { serveWarehouse } from './warehouse-server.mjs'
import { serveWorkspace } from './workspace-server.mjs'
const file=new URL('dist/Afterimage.html',import.meta.url)
const port=Number(process.env.PORT || 4176)
const stop=message=>{console.error(message);process.exit(1)}
if(!Number.isInteger(port)||port<0||port>65535)stop('PORT must be a whole number from 0 to 65535. You set '+process.env.PORT+'.')
if(!existsSync(file))stop('dist/Afterimage.html is missing. Start with "npm start", which builds it first.')
const server=createServer((req,res)=>{
  if(req.url==='/api/workspace')return serveWorkspace(req,res)
  if(req.url==='/workspace'){
    try{
      const page=readFileSync(new URL('dist/Workspace.html',import.meta.url))
      return res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'}).end(page)
    }catch{return res.writeHead(503).end('Rebuild the sandbox with npm run build.')}
  }
  if(req.url==='/examples/Tabletop-room.glb'||req.url==='/examples/Tabletop-room-alt.glb'){
    try{
      const bin=readFileSync(new URL('.'+req.url,import.meta.url))
      return res.writeHead(200,{'Content-Type':'model/gltf-binary','Cache-Control':'no-store'}).end(bin)
    }catch{return res.writeHead(404).end()}
  }
  if(req.url==='/api/warehouse')return serveWarehouse(req,res)
  if(req.url==='/warehouse'){
    try{
      const page=readFileSync(new URL('dist/Warehouse.html',import.meta.url))
      return res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'}).end(page)
    }catch{return res.writeHead(503).end('Rebuild the sandbox with npm run build.')}
  }
  if(req.url==='/api/mujoco')return serveMuJoCo(req,res)
  if(req.url==='/api/screen')return serveScreen(req,res)
  if(req.url==='/api/v2')return serveModel(req,res)
  if(req.url==='/api/hidden')return serveHidden(req,res)
  if (req.url!=='/' && req.url!=='/Afterimage.html') return res.writeHead(404).end()
  let html
  try {html=readFileSync(file)}
  catch {return res.writeHead(503).end('Rebuild the sandbox and refresh.')}
  res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'})
  res.end(html)
})
server.once('error',e=>{
  if(e.code==='EADDRINUSE')stop('Port '+port+' is already in use (EADDRINUSE). Afterimage may already be running at http://127.0.0.1:'+port+
    '\nTo use another port, run this from the afterimage folder:\n'+(process.platform==='win32'
      ?'  PowerShell:      $env:PORT='+(port+4)+'; npm --prefix sandbox start\n  Command Prompt:  set PORT='+(port+4)+'&& npm --prefix sandbox start'
      :'  PORT='+(port+4)+' npm --prefix sandbox start'))
  if(e.code==='EACCES')stop('This system does not allow port '+port+' (EACCES). Set PORT to another number, such as 4180.')
  throw e
})
server.listen(port,'127.0.0.1',()=>console.log('Afterimage running at http://127.0.0.1:'+server.address().port))
