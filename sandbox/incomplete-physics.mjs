// Benchmarks are intentionally serial so the two timings do not compete.
import {execFileSync} from 'node:child_process'
const python=process.platform==='win32'?'../.venv/Scripts/python.exe':'../.venv/bin/python'
const args=new Set(process.argv.slice(2))
for(const strategy of ['native','coarse']){
  for(const script of args.has('--verify-only')?['verify_blind']:['blind_search','verify_blind']){
    execFileSync(python,['-B','-u','mujoco_native/'+script+'.py','--strategy',strategy],
      {stdio:'inherit',windowsHide:true})
  }
}

