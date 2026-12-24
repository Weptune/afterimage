// Checks what a new user meets first: the server, its error messages and the offline page.
import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {startServer} from './test-env.mjs'

const serve=fileURLToPath(new URL('serve.mjs',import.meta.url))
const start=port=>spawnSync(process.execPath,[serve],{env:{...process.env,PORT:port},encoding:'utf8',timeout:60000})

const [a,b]=await Promise.all([startServer(),startServer()])
try{
  assert.notEqual(a.url,b.url,'Two test runs must not share a port')
  for(const {url} of [a,b]){
    const page=await fetch(url)
    assert.equal(page.status,200)
    assert.match(page.headers.get('content-type'),/text\/html/)
    assert.match(await page.text(),/<title>/)
    assert.equal((await fetch(url+'/api/mujoco',{method:'POST',body:'{}'})).status,403)
  }
  const port=new URL(a.url).port,taken=start(port)
  assert.equal(taken.status,1)
  assert(taken.stderr.includes('Port '+port+' is already in use'),taken.stderr)
  assert.doesNotMatch(taken.stderr,/at Server|node:net/,'A busy port should print advice, not a stack trace')
  const wrong=start('abc')
  assert.equal(wrong.status,1)
  assert.match(wrong.stderr,/PORT must be a whole number/)
}finally{
  a.server.kill()
  b.server.kill()
}

const page=readFileSync(new URL('dist/Afterimage.html',import.meta.url),'utf8')
assert.equal(page.match(/AGFzbQ[\w+/=]{1000}/g).length,1,'The Rapier engine should be stored once')
for(const notice of ['three.js authors','Dimforge EURL','Lucide Contributors','SIL OPEN FONT LICENSE','Arjun Barrett',
  'Jameson Little','Farama Foundation'])assert(page.includes(notice),'Missing licence notice: '+notice)
console.log('Server start, busy port, bad port, offline page size and licence notices passed.')
