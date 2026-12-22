import { createServer } from 'node:http'
import { readFileSync } from 'node:fs'
import { serveModel } from './v2-server.mjs'
import { serveScreen } from './screen-server.mjs'
import { serveMuJoCo } from './mujoco-server.mjs'
import { serveHidden } from './hidden-server.mjs'
const file=new URL('dist/Afterimage.html',import.meta.url)
const port=Number(process.env.PORT || 4176)
createServer((req,res)=>{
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
}).listen(port,'127.0.0.1',()=>console.log('Afterimage running at http://127.0.0.1:'+port))
