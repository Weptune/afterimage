// Someone drops a model of a room on the app: it says what can move, offers goals, and solves one.
import assert from 'node:assert/strict'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {openBrowser} from './test-env.mjs'
import {glb,room} from './understand.lib.mjs'

const parts=room().flatMap(([name,list])=>list.length===1?[[name,list[0],null]]:[[name,null,null],...list.map((g,i)=>[name+(i?'_leg_'+i:'_top'),g,name])])
const browser=await openBrowser()
try{
  const p=await browser.newPage({viewport:{width:1440,height:900}}),errors=[]
  p.on('pageerror',e=>errors.push(e.stack))
  await p.goto(pathToFileURL(fileURLToPath(new URL('./dist/Afterimage.html',import.meta.url))).href+'#editor')
  await p.waitForSelector('#picker',{state:'attached'})
  const shot=async n=>process.env.SHOTS&&p.screenshot({path:process.env.SHOTS+'/'+n+'.png'})
  await p.setInputFiles('#picker',{name:'Living-room.glb',mimeType:'model/gltf-binary',buffer:glb(parts)})
  await p.waitForSelector('#confirmImport')
  assert(await p.isChecked('#things'))
  assert.equal(await p.inputValue('#units'),'auto')
  await shot('1-dialog')
  await p.click('#confirmImport')
  await p.waitForSelector('[data-idea]',{timeout:90000})
  const text=await p.textContent('#dialogContent')
  await shot('2-found')
  assert.match(text,/I found 9 things\. 5 can move/)
  assert.match(text,/Pendant lamp \(nothing under it\)/)
  assert.match(text,/Sizes read as metres/)
  const ideas=await p.$$eval('[data-idea]',b=>b.map(x=>x.textContent))
  assert.deepEqual(ideas,['Get the football into the bowl','Knock the mug off the table','Hit the chair without touching the table'])
  assert.equal(await p.inputValue('#editorGoal'),'')
  await p.click('[data-idea="2"]')
  await p.waitForFunction(()=>/\d+ of 255 launches succeeded/.test(document.body.innerText),null,{timeout:150000})
  assert(+(await p.innerText('body')).match(/(\d+) of 255 launches succeeded/)[1]>20)
  await shot('3-solved')
  assert.equal(await p.inputValue('#goalText'),ideas[2])
  // A scene with nothing to throw gets a ball.
  await p.click('#exitLab')
  await p.setInputFiles('#picker',{name:'chair.glb',mimeType:'model/gltf-binary',buffer:glb(parts.filter(([n,,q])=>/^(Floor|Chair)/.test(q??n)))})
  await p.click('#confirmImport')
  await p.waitForSelector('[data-idea]')
  assert.match(await p.textContent('#dialogContent'),/adds a ball/)
  await p.click('[data-idea]')
  await p.waitForFunction(()=>/[1-9]\d* of 255 launches succeeded/.test(document.body.innerText),null,{timeout:150000})
  await shot('4-ball')
  assert.deepEqual(errors,[])
}finally{await browser.close()}
console.log('Opening a model passed')
