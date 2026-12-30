import { existsSync, readFileSync, mkdirSync, writeFileSync, renameSync, rmSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const need=22
if(parseInt(process.versions.node)<need){
  console.error('Afterimage needs Node.js '+need+' or newer. This is '+process.version+'. Get a newer one from https://nodejs.org/ and try again.')
  process.exit(1)
}
const { build } = await import('esbuild').catch(()=>{
  console.error('The dependencies are not installed. From the afterimage folder, run: npm --prefix sandbox ci')
  process.exit(1)
})
const read = p => readFileSync(p,'utf8')
const worker = await build({
  entryPoints:['src/worker.js'], bundle:true,write:false,minify:true,
  target:'es2022',format:'iife',charset:'utf8'
})
const bundle = await build({
  entryPoints:['src/main.js'], bundle:true, write:false, minify:true, legalComments:'inline',
  loader:{'.afterimage':'text','.aiworld':'text','.xml':'text','.webm':'base64'},
  target:'es2022', format:'iife', charset:'utf8'
})
// The page and its worker both embed the Rapier engine (1.9 MB). Store it once and join it back when the page loads.
const once = (text,part) => {
  const halves=text.split(part)
  if(halves.length!==2)throw Error('Expected one copy of the Rapier engine, found '+(halves.length-1))
  return halves
}
const workerText=worker.outputFiles[0].text
const engine=workerText.match(/"AGFzbQ[\w+/=]+"/)[0]
const literal=text=>JSON.stringify(text).replaceAll('</','<\\/')
const [head,tail]=once(workerText,engine.slice(1,-1))
const script='const __RAPIER_WASM__='+engine+',__FUTURE_WORKER__='+literal(head)+'+__RAPIER_WASM__+'+literal(tail)+';\n'+
  once(bundle.outputFiles[0].text,engine).join('__RAPIER_WASM__')
const font = readFileSync('node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2').toString('base64')
const css = read('src/style.css').replace('LOCAL_FONT',font)+'\n'+read('src/explore.css')+'\n'+read('src/futures.css')+'\n'+read('src/compare.css')+'\n'+read('src/mujoco.css')+'\n'+read('src/hidden.css')+'\n'+read('src/design.css')+'\n'+read('src/learn.css')+'\n'+read('src/film.css')
const html = read('src/index.html').replace('<!--style-->',()=>'<style>'+css+'\n'+read('src/studio.css')+'\n'+read('src/builder.css')+'</style>')
  .replace('<!--script-->',()=>'<script>'+script+'</script>')
const notices = [
  ...['three','@dimforge/rapier3d-compat','lucide','@fontsource-variable/inter'].map(name=>[name,'node_modules/'+name+'/LICENSE']),
  ['Draco (inside three)','licenses/draco.txt'],
  ['fflate (inside three)','licenses/fflate.txt'],
  ['base64-js (inside @dimforge/rapier3d-compat)','licenses/base64-js.txt'],
  ['Sample films, from the Morpheus real-world physics videos','licenses/morpheus.txt'],
  ['half_cheetah.xml from Gymnasium','examples/half_cheetah_sac/GYMNASIUM_LICENSE.txt'],
  ['Afterimage','../LICENSE']
].filter(([,path])=>!path.startsWith('..')||existsSync(path)).map(([name,path])=>name+'\n'+read(path)).join('\n\n')
mkdirSync('dist',{recursive:true})
const standalone=html+'\n<!--\n'+notices.replaceAll('--','- -')+'\n-->'
// Tests may be reading these pages, so leave an unchanged file alone and swap a changed one in whole.
const save = (name,text) => {
  const path='dist/'+name,draft=path+'.'+process.pid
  try{if(read(path)===text)return}catch{}
  writeFileSync(draft,text)
  try{renameSync(draft,path)}
  catch{writeFileSync(path,text);rmSync(draft,{force:true})}
}
save('Afterimage.html',standalone)
const warehouse=await build({entryPoints:['src/warehouse.js'],bundle:true,write:false,minify:true,target:'es2022',format:'iife'})
save('Warehouse.html',read('src/warehouse.html')
  .replace('<!--style-->',()=>'<style>'+read('src/warehouse.css').replace('LOCAL_FONT',font)+'</style>')
  .replace('<!--script-->',()=>'<script>'+literalScript(warehouse.outputFiles[0].text)+'</script>')+
  '\n<!--\n'+notices.replaceAll('--','- -')+'\n-->')
const workspace=await build({entryPoints:['src/workspace.js'],bundle:true,write:false,minify:true,target:'es2022',format:'iife'})
save('Workspace.html',read('src/workspace.html')
  .replace('<!--style-->',()=>'<style>'+read('src/workspace.css').replace('LOCAL_FONT',font)+'</style>')
  .replace('<!--script-->',()=>'<script>'+literalScript(workspace.outputFiles[0].text)+'</script>')+
  '\n<!--\n'+notices.replaceAll('--','- -')+'\n-->')
function literalScript(text){return text.replaceAll('</','<\\/')}
save('Build-a-world.html',standalone.replace('<body>','<body data-start="build">'))
save('High-arc.html',standalone.replace('<body>','<body data-start="showcase">'))
save('Afterimage-Studies.html',standalone.replace('<body>','<body data-start="studies">'))
console.log('Built dist/Afterimage.html, dist/Warehouse.html, dist/Workspace.html, dist/Build-a-world.html, dist/Afterimage-Studies.html and dist/High-arc.html')
