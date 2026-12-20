import {execFileSync} from 'node:child_process'

const python = process.platform === 'win32' ? '../.venv/Scripts/python.exe' : '../.venv/bin/python'
function run(name, ...args) {
  execFileSync(python, ['-B', '-u', 'mujoco_native/' + name + '.py', ...args],
    {stdio: 'inherit', windowsHide: true})
}

if (process.argv.includes('--verify-only')) {
  run('mass_intervention', '--verify-only')
} else {
  run('trace_context')
  run('mass_intervention')
}
