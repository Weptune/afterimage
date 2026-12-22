import {execFileSync} from 'node:child_process'

const python = process.platform === 'win32' ? '../.venv/Scripts/python.exe' : '../.venv/bin/python'
function run(name, ...args) {
  execFileSync(python, ['-B', '-u', 'mujoco_native/' + name + '.py', ...args],
    {stdio: 'inherit', windowsHide: true})
}

if (process.argv.includes('--planning')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('check_planning')
} else if (process.argv.includes('--proposal')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('check_proposal')
} else if (process.argv.includes('--train-decision-study')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('decision_study_data')
  run('decision_study_train')
} else if (process.argv.includes('--evaluate-decision-study')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('decision_study_eval', ...(process.argv.includes('--resume') ? ['--resume'] : []))
  run('decision_study_verify')
  run('decision_study_coverage')
} else if (process.argv.includes('--verify-decision-study')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('decision_study_verify', '--check')
} else if (process.argv.includes('--decision')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('check_decision')
} else if (process.argv.includes('--rank')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('rank_frozen_check')
  run('rank_motor')
  run('rank_motor_verify')
} else if (process.argv.includes('--verify-ranking')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('rank_motor_verify', '--check')
} else if (process.argv.includes('--train-study')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('motor_study_data')
  run('motor_study_train')
} else if (process.argv.includes('--evaluate-study')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('motor_study_eval')
  run('motor_study_verify')
} else if (process.argv.includes('--verify-study')) {
  process.env.OPENBLAS_NUM_THREADS = '1'
  run('motor_study_verify', '--verify-only')
} else if (process.argv.includes('--motor')) {
  run('check_motor')
} else if (process.argv.includes('--verify-only')) {
  run('mass_intervention', '--verify-only')
} else {
  run('trace_context')
  run('mass_intervention')
}
