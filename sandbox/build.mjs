import { build } from 'esbuild'
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const read = p => readFileSync(p,'utf8')
const worker = await build({
  entryPoints:['src/worker.js'], bundle:true,write:false,minify:true,
  target:'es2022',format:'iife',charset:'utf8'
})
const bundle = await build({
  entryPoints:['src/main.js'], bundle:true, write:false, minify:true, legalComments:'inline',
  loader:{'.afterimage':'text','.aiworld':'text','.xml':'text'},
  define:{__FUTURE_WORKER__:JSON.stringify(worker.outputFiles[0].text)},
  target:'es2022', format:'iife', charset:'utf8'
})
const font = readFileSync('node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2').toString('base64')
const css = read('src/style.css').replace('LOCAL_FONT',font)+'\n'+read('src/explore.css')+'\n'+read('src/compare.css')+'\n'+read('src/mujoco.css')+'\n'+read('src/hidden.css')
const html = read('src/index.html').replace('<!--style-->',()=>'<style>'+css+'\n'+read('src/studio.css')+'\n'+read('src/builder.css')+'</style>')
  .replace('<!--script-->',()=>'<script>'+bundle.outputFiles[0].text+'</script>')
const notices = ['three','@dimforge/rapier3d-compat','lucide','@fontsource-variable/inter'].map(name=>
  name+'\n'+read('node_modules/'+name+'/LICENSE')).join('\n\n')
mkdirSync('dist',{recursive:true})
const standalone=html+'\n<!--\n'+notices.replaceAll('--','- -')+'\n-->'
writeFileSync('dist/Afterimage.html',standalone)
writeFileSync('dist/Build-a-world.html',standalone.replace('<body>','<body data-start="build">'))
writeFileSync('dist/High-arc.html',standalone.replace('<body>','<body data-start="showcase">'))
writeFileSync('dist/Afterimage-Studies.html',standalone.replace('<body>','<body data-start="studies">'))
console.log('Built dist/Afterimage.html, dist/Build-a-world.html, dist/Afterimage-Studies.html and dist/High-arc.html')
