// Offline sampling by law family only. No filtering on outcomes or goals.
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import {root,read,signature} from '../../sandbox/pilot/gen2-data/build.mjs'
import {load} from '../../sandbox/pilot/gen2-data/evaluate.mjs'
import {heldOut,digest} from '../../sandbox/pilot/gen2-data/design.mjs'
import assert from 'node:assert/strict'
const dir=join(root,'pilot/shared')
const manifest=read(join(dir,'manifest.json'))
assert.equal(manifest.config.code,signature())
assert.deepEqual(Object.keys(manifest.blocks),['b0-r0'])
const cases=load(dir,manifest.blocks['b0-r0'],'private/b0-r0.answers.gz').filter(r=>heldOut.includes(r.primary))
assert.equal(cases.length,60)
const ids=[...new Set(cases.flatMap(r=>r.ids))].sort()
writeFileSync('docs/evidence/afterimage-gen2-factorial/requests.json',JSON.stringify({manifest:digest(manifest),ids},null,2)+'\n')
console.log(ids.length,'public IDs')
