import {spawnSync} from 'node:child_process';import {followBar} from '../../src/bar.js';import {emptyScene} from '../../src/track.js';import {writeFileSync} from 'node:fs'
// node benchmark/film/arms-tracks.mjs FILM.mp4 PICTURE X Y OUT.json. Follow the arm at X, Y (in a film scaled to 640 wide). Needs ffmpeg.
const [,,f,i,x,y,out]=process.argv,W=640,H=512
const raw=spawnSync('ffmpeg',['-v','error','-i',f,'-vf',`scale=${W}:${H}`,'-f','rawvideo','-pix_fmt','rgba','-'],{maxBuffer:3e9}).stdout,S=W*H*4,n=raw.length/S|0,fr=i=>new Uint8ClampedArray(raw.buffer,raw.byteOffset+i*S,S)
const empty=emptyScene(Array.from({length:21},(_,k)=>fr(Math.floor(k*(n-1)/20))),W,H)
const t=performance.now(),r=await followBar(fr,n,W,H,{i:+i,x:+x,y:+y},{empty});console.log(n,'found',r.points.filter(Boolean).length,'whole',r.points.filter(p=>p?.whole).length,r.long,r.wide,(performance.now()-t|0)+'ms',r.points[0],r.points[100])
writeFileSync(out,JSON.stringify({W,H,fps:30,n,points:r.points}))
