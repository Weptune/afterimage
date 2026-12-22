import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const dir=new URL('../../../docs/evidence/afterimage-general/',import.meta.url)
const read=(name,base=import.meta.url)=>readFileSync(new URL(name,base),'utf8').replaceAll('\r\n','\n')
const changes=JSON.parse(read('../../test-output/general-v1/goal-selection/changes.json'))
const results=JSON.parse(read('goal-selection.json',dir)).runs
const risks=JSON.parse(read('goal-risk.json',dir)).runs
const data={}
for(const [engine,run] of Object.entries(results)){
  const {groups,checks,episodes}=run
  const risk=risks[engine]
  const cases=changes[engine]
  const group=groups.all
  assert.equal(cases.length,group.arms.goal.actionChanges)
  data[engine]={episodes,checks,cases,group,menus:risk.menus,risk:risk.groups.all,
    signals:Object.entries(groups).filter(([k])=>k.startsWith('goal/')).map(([k,v])=>
      [k.slice(5),v.count,v.arms.hybrid,v.arms.goal])}
}
const theme=read('view.html').split('<style>')[1].split('</style>')[0]
const view=read('goal_view.html').replace('/*THEME*/',()=>theme)
  .replace('/*DATA*/{}',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
if(process.argv.includes('--check'))assert(read('goal-selection.html',dir)===view,'Stale goal selection dashboard')
else writeFileSync(new URL('goal-selection.html',dir),view)
