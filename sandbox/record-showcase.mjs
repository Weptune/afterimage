// Capture the real input field, live worker results and exact replay poses.
// The timing of typing and search is edited for the reel.
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {writeFileSync,unlinkSync} from 'node:fs'
import {chromium} from 'playwright'
import {pathToFileURL} from 'node:url'
import {studies} from './src/vault.js'

const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--font-render-hinting=none']})
const names={arc:'High-Arc',chain:'Chain-Reaction',bank:'Bank-Shot'}
const file=id=>'Afterimage-'+names[id]+'.mp4'
async function capture({id,mission,sweep}){
  const page=await browser.newPage({viewport:{width:1280,height:720},deviceScaleFactor:1.5})
  const encoder=spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','image2pipe',
    '-framerate','30','-vcodec','mjpeg','-i','pipe:0','-an','-c:v','libx264','-preset','veryfast',
    '-crf','15','-vf','scale=in_range=full:out_range=limited,format=yuv420p','-color_range','tv',
    '-movflags','+faststart','dist/'+file(id)],{stdio:['pipe','inherit','inherit'],windowsHide:true})
  const done=once(encoder,'close')
  async function take(n=1){
    const image=await page.screenshot({type:'jpeg',quality:97,caret:'initial'})
    for(let i=0;i<n;i++)if(!encoder.stdin.write(image))await once(encoder.stdin,'drain')
  }
  try{
    await page.goto(pathToFileURL('dist/High-arc.html').href+'?compose#showcase/'+id)
    await page.waitForSelector('#boot',{state:'hidden'})
    await page.locator('#request').focus()
    await page.mouse.move(7,365)
    console.log(id,'typing')
    await take(7)
    for(const c of mission){
      await page.keyboard.type(c)
      await take(c===' '?3:2)
    }
    await take(9)
    await page.keyboard.press('Enter')
    const found=page.locator('#verdict[data-ok="true"]')
    for(let i=0;i<14&&!await found.count();i++)await take(2)
    await found.waitFor()
    console.log(id,await page.textContent('#matchCount'),'matches')
    await take(22)
    for(const [selector,n] of [['#pathsGoal',15],['#pathsSolo',10]]){
      await page.locator(selector).evaluate(b=>b.click())
      await take(n)
    }
    for(let t=2;t<=sweep.seconds*60;t+=2){
      await page.evaluate(t=>{
        const slider=document.getElementById('timeline')
        slider.value=t
        slider.dispatchEvent(new Event('input'))
        return new Promise(resolve=>requestAnimationFrame(()=>resolve()))
      },t)
      await take()
    }
    await take(20)
  }finally{
    encoder.stdin.end()
    await page.close()
  }
  if((await done)[0]!==0)throw Error('Encoding failed')
  console.log('Saved',file(id))
}
try{
  const choice=process.argv[2]
  for(const study of studies)if(!choice||choice===study.id)await capture(study)
  if(!choice||choice==='join'){
    const list='dist/playlist.txt'
    writeFileSync(list,studies.map(s=>"file '"+file(s.id)+"'").join('\n'))
    const join=spawn('ffmpeg',['-loglevel','error','-y','-f','concat','-i',list,
      '-c','copy','-movflags','+faststart','dist/Afterimage-Studies.mp4'],{windowsHide:true,stdio:'inherit'})
    if((await once(join,'close'))[0]!==0)throw Error('Could not join clips')
    unlinkSync(list)
  }
}finally{await browser.close()}
