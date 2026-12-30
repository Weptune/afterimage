import { build } from 'esbuild'
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const app=await build({absWorkingDir:process.cwd(),entryPoints:['app.mjs'],bundle:true,write:false,minify:true,legalComments:'inline',target:'es2022',charset:'utf8'})
const font=readFileSync('../node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2').toString('base64')
const html=readFileSync('index.html','utf8').replace('FONT_DATA',font).replace('/*APP*/',()=>app.outputFiles[0].text.replaceAll('</script','<\\/script'))
mkdirSync('../dist',{recursive:true})
writeFileSync('../dist/Afterimage-Blindside.html',html)
