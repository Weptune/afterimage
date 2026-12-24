import {make, shapes, sample} from './world.js'
import {validate} from './document.js'
import {compileScenario} from './scenario.js'
import {emptyContext} from './context.js'
import {compileBlueprint, tryParseProceduralPrompt, proceduralStarters, extractInlineSeed, MAX_SEED} from './procedural-world.js'
import {compileScene, SCENE_FORMAT} from './scene-ir.js'
import {detectUnsupportedPhysics, extractAssistantPayload} from './scene-writers.js'
import {HANDWRITTEN_SCENES} from './scene-examples-15.js'
import {buildCoverageReport, splitPromptSentences} from './coverage.js'
import {verifyClaims} from './claims.js'

// Examples go through exactly the same compiler and planner as typed prompts.
export const classicStarters=[
  ['High arc','A red ball, a 2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.'],
  ['Chain reaction','A heavy orange ball facing a row of 10 teal dominoes spaced 55 cm apart. Knock over all the dominoes.'],
  ['Ramp & tower','A 4 kg purple ball, a yellow ramp and a stack of 5 blue cubes. Move at least 3 blocks.'],
  ['Cross shot','A green ball, an orange cylinder 3 m away and a pink target 4 m ahead offset 1.5 m right. Hit the target without touching the cylinder.'],
  ['Relay','A heavy blue ball, a red ball 2 m away and a yellow target 3 m ahead. Hit the target via the red ball.'],
  ['Moon shot','A purple ball and a green target 12 m apart with a 3 m tall wall between them in moon gravity. Hit the target without touching the wall.']
]
export const starters=[...classicStarters]
export const sceneExamples=HANDWRITTEN_SCENES.map(s=>({id:s.id,name:s.spec.name,prompt:s.prompt,spec:s.spec}))
export {proceduralStarters, compileBlueprint, compileScene, extractInlineSeed, MAX_SEED}
const colors={red:'#df3e36',orange:'#fb782d',yellow:'#efbf36',green:'#43aa5b',teal:'#15a79c',
  blue:'#4168e0',purple:'#9453d4',pink:'#e9539d',black:'#292b31',gray:'#797c86',white:'#f6f6f3'}
const nouns={ball:'Ball',sphere:'Ball',box:'Box',block:'Box',cube:'Box',crate:'Box',wall:'Wall',barrier:'Wall',
  target:'Target',ramp:'Ramp',domino:'Domino',cylinder:'Cylinder',cone:'Cone'}
const amounts='zero one two three four five six seven eight nine ten eleven twelve'.split(' ')
const fail=message=>{throw Error(message)}
function bounded(x,lo,hi,label){
  if(!Number.isFinite(x)||x<lo||x>hi)fail(label+' must be between '+lo+' and '+hi+'.')
  return x
}
const distance=(n,u)=>bounded(+n/(u==='cm'?100:1),.05,50,'Distance in metres')
const length='(\\d*\\.?\\d+)\\s*(cm|m)'
const matchEnd=pattern=>new RegExp(' '+pattern+'$')
const lateral=matchEnd('(?:offset )?'+length+' (?:to the )?(left|right)')
const interval=matchEnd('(?:spaced )?'+length+' apart')
const relative=matchEnd(length+' (?:away|ahead|(?:beyond|after|from) (?:the )?([a-z]+))')
const tall=new RegExp('^'+length+' (?:high|tall) ')
const mass=/^(\d*\.?\d+)\s*kg /
const count=/^(\d+) /
const singular=s=>s.replace(/boxes$/,'box').replace(/dominoes$/,'domino').replace(/s$/,'')
const noun=s=>Object.hasOwn(nouns,singular(s))?nouns[singular(s)]:null

function parseGroup(phrase,previous){
  let text=phrase.replace(/^(?:a|an|the) /,''),m
  let offset=0,spacing,gap
  if((m=text.match(lateral))){
    offset=distance(m[1],m[2])*(m[3]==='right'?1:-1)
    text=text.slice(0,m.index)
  }
  if((m=text.match(relative))){
    if(!previous)fail('Place a first object before specifying a distance.')
    if(m[3]&&noun(m[3])!==previous.role)fail('Measure from the preceding group ('+previous.role+').')
    gap=distance(m[1],m[2])
    text=text.slice(0,m.index)
  }
  if((m=text.match(interval))){
    spacing=distance(m[1],m[2])
    text=text.slice(0,m.index)
  }
  const group=text.match(/^(row|line|stack|tower) of /)
  const stack=group&&['stack','tower'].includes(group[1])
  if(group)text=text.slice(group[0].length)
  const attrs={}
  function set(key,val){
    if(Object.hasOwn(attrs,key))fail('Specify only one '+key+' for “'+phrase+'”.')
    attrs[key]=val
  }
  while(text.includes(' ')){
    const word=text.split(' ')[0]
    if((m=text.match(tall)))set('height',distance(m[1],m[2]))
    else if((m=text.match(mass)))set('mass',bounded(+m[1],.01,100,'Mass in kg'))
    else if((m=text.match(count)))set('count',bounded(+m[1],1,stack?12:40,'Count'))
    else{
      if(Object.hasOwn(colors,word))set('color',colors[word])
      else if(word==='heavy'||word==='light')set('mass',word==='heavy'?5:.25)
      else if(word==='small'||word==='large')set('scale',word==='small'?.65:1.5)
      else if(word==='fixed'||word==='static'||word==='dynamic')set('dynamic',word==='dynamic')
      else if(word==='bouncy')set('bounce',.85)
      else if(word==='slippery')set('friction',.08)
      else fail('I can’t place “'+phrase+'”. Check “'+word+'” or separate objects with commas.')
      m=[word+' ']
    }
    text=text.slice(m[0].length)
  }
  const role=noun(text)
  if(!role)fail('Unknown object “'+text+'”. Try a ball, wall, target, ramp, box, domino, cylinder or cone.')
  const n=attrs.count??1
  if(!attrs.count&&(group||text!==singular(text)))fail('Give a count, like “8 dominoes” or “a stack of 4 boxes”.')
  if(stack&&!['Box','Cylinder','Domino'].includes(role))fail('Stack boxes, cylinders or dominoes.')
  if(spacing&&(stack||n<2))fail('Spacing needs a row of at least two objects.')
  const kind=['Wall','Target'].includes(role)?'Box':role
  const base=role==='Wall'?[.32,1.75,3.6]:role==='Target'?[.65,1.55,1.55]:shapes[kind][0]
  const size=base.map(x=>x*(attrs.scale??1))
  if(attrs.height){
    if(attrs.scale||role==='Ball')fail('Use small or large for a ball, or one height for other shapes.')
    size[1]=bounded(attrs.height,.1,10,'Height in metres')
  }
  const dynamic=attrs.dynamic??!['Wall','Target','Ramp'].includes(role)
  if(!dynamic&&attrs.mass)fail('Mass needs a dynamic object.')
  const pitch=spacing??(role==='Domino'?.55:size[0]+.35)
  if(n>1&&!stack&&pitch<=size[0])fail('Space these centres more than '+size[0].toFixed(2)+' m apart.')
  const options={size,dynamic}
  if(role==='Wall')options.color='#687581'
  if(role==='Target')options.color=colors.blue
  if(role==='Ramp')options.rot=[0,180,0]
  for(const k of ['color','mass','bounce','friction'])if(attrs[k]!=null)options[k]=attrs[k]
  return {role,kind,n,stack,pitch,options,gap,offset}
}

function suggest(items,actor){
  const other=items.filter((o,i)=>i!==actor)
  const target=other.find(o=>o.name==='Target')
  if(target)return 'Hit the target'+(other.some(o=>o.name==='Wall')?' without touching the wall':'')
  if(other.some(o=>o.kind==='Domino'&&o.dynamic))return 'Knock over all the dominoes'
  if(other.some(o=>o.kind==='Box'&&o.dynamic))return 'Move all the blocks'
  return other.length?'Hit '+other.at(-1).name:'Travel 3 m'
}

// Distances in an “apart … between them” construction refer to the
// endpoints, not to spacing within a repeated group.
function midpoint(phrases){
  if(!phrases.at(-1).endsWith(' between them'))return phrases
  const m=phrases[1]?.match(matchEnd(length+' (?:apart|away)'))
  if(phrases.length!==3||!m)fail('Try “a ball and a target 8 m apart with a wall between them”.')
  const half=distance(m[1],m[2])/2
  const middle=phrases[2].slice(0,-' between them'.length)
  return [phrases[0],middle+' '+half+' m ahead',phrases[1].slice(0,m.index)+' '+half+' m ahead']
}

export function buildLegacyPrompt(input, seed, opts={}){
  const source=input.trim()
  if(!source)fail('Describe a world in up to 640 characters, or paste a JSON blueprint.')
  const extracted=extractAssistantPayload(source)
  if(extracted){
    const parsed=extracted.parsed
    if(parsed?.refused===true){
      fail('Assistant refused: '+String(parsed.reason||'This scene uses physics that Afterimage does not support.'))
    }
    if(parsed?.format===SCENE_FORMAT){
      return compileScene({...parsed,_source:extracted.jsonText},{runSettle:Boolean(opts.runSettle),runRapierPreflight:Boolean(opts.runRapierPreflight),allowUnparsedGoal:opts.allowUnparsedGoal!==false})
    }
    // Preserve the blueprint's own seed unless caller explicitly passes a seed override
    return compileBlueprint(parsed, seed!==undefined&&parsed.seed===undefined?seed:undefined)
  }
  if(source.startsWith('{')||source.startsWith('```'))fail('Invalid scene/blueprint JSON. Check braces, commas and quotes.')
  if(source.length>640)fail('Describe a world in up to 640 characters.')
  const procBp=tryParseProceduralPrompt(source, seed??1)
  if(procBp)return compileBlueprint(procBp)
  // Only sentence boundaries split off a goal. Decimal points belong to quantities.
  const sentences=source.replace(/[.?!]+$/,'').split(/(?:[.!?]\s+|\n+|\s*;\s*|\s+goal:\s*)/i)
  if(sentences.length>2)fail('Use one sentence for the world and one for the goal.')
  const split=splitPromptSentences(source)
  let scene=split.sceneText, goal=split.goalText
  scene=scene.toLowerCase().replace(/\s+/g,' ').trim()
    .replace(/^(?:please )?(?:make|build|create|place|add|put|set up) /,'')
    .replace(/^(?:a )?(?:scene|world) with /,'')
    .replace(/\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/g,s=>amounts.indexOf(s))
    .replace(/\bgrey\b/g,'gray').replace(/(cm|m)-tall\b/g,'$1 tall')
    .replace(/(\d)\s*met(?:er|re)s?\b/g,'$1 m').replace(/(\d)\s*centimet(?:er|re)s?\b/g,'$1 cm')
  const world=sample('empty'),items=world.items
  scene=scene.replace(/(?:,? (?:in|with|under) |, )(?:(moon|earth|mars) gravity|gravity (?:of )?(\d*\.?\d+)(?:\s*m\/s[²2])?)$/,(_,planet,n)=>{
    world.gravity=planet?{moon:1.62,earth:9.81,mars:3.71}[planet]:bounded(+n,0,30,'Gravity')
    return ''
  })
  const groups=[]
  const phrases=scene.split(/\s*,\s*(?:and |then )?| (?:and then|and|then|with|facing|followed by) /)
  const ordered=midpoint(phrases)
  for(const phrase of ordered){
    const g=parseGroup(phrase,groups.at(-1))
    if(ordered!==phrases&&(g.n!==1||g.offset))
      fail('Use three single objects in a straight line for “between them”.')
    if(items.length+g.n>64)fail('Use at most 64 objects per prompt.')
    const prev=items.at(-1),[w,h]=g.options.size
    const clearance=prev?(prev.size[0]+w)/2:0
    const step=g.gap??Math.max(clearance+1,prev?.kind==='Ball'?3.5:3)
    if(prev&&step<=clearance)fail('Increase the centre distance to more than '+clearance.toFixed(2)+' m.')
    const x=prev?prev.pos[0]+step:0,z=(prev?.pos[2]??0)+g.offset
    for(let j=0;j<g.n;j++){
      const pos=[x+(g.stack?0:j*g.pitch),h/2+(g.stack?j*h:0),z]
      items.push(make(g.kind,pos,{...structuredClone(g.options),name:g.role}))
    }
    groups.push(g)
  }
  const span=items.at(-1).pos[0]
  if(span>100||items.some(o=>Math.abs(o.pos[2])>50||o.pos[1]+o.size[1]/2>100))
    fail('Keep the scene within 100 m along each axis and 50 m either side of the launch line.')
  const totals={},seen={}
  for(const o of items)totals[o.name]=(totals[o.name]??0)+1
  for(const o of items){
    o.pos[0]-=span/2
    const key=o.name
    if(totals[key]>1)o.name+=' '+(seen[key]=(seen[key]??0)+1)
  }
  const actor=items.findIndex(o=>o.dynamic)
  if(actor<0)fail('Include a movable object to launch, like a ball.')
  world.name=groups.slice(0,3).map(g=>(g.n>1?g.n+' × ':'')+g.role).join(' · ')+(groups.length>3?' …':'')
  const suggested=!goal?.trim()
  goal=goal?.trim()||suggest(items,actor)
  if(goal.length>320)fail('Use at most 320 characters for the goal.')
  const result=compileScenario(goal,{engine:'rapier',world,actor})
  const deadline=Math.max(...result.goal.rules.map(r=>r.deadline??0))
  const seconds=[4,6,10].find(s=>s>=deadline)
  if(!seconds)fail('Use a deadline of 10 seconds or less.')
  const builder={source,goal,actor:items[result.goal.actor].id}
  world.context={...emptyContext(),extensions:{builder}}
  validate(world,new Map())
  return {world,actor:result.goal.actor,goal,lines:result.lines,suggested,seconds}
}

export function buildPrompt(input, seed, opts={}){
  const source=String(input??'').trim()
  if(!source)fail('Describe a world in up to 640 characters, or paste a JSON scene/blueprint.')
  const extracted=extractAssistantPayload(source)
  const isPastedJson=Boolean(extracted)
  let res
  if(isPastedJson){
    res=buildLegacyPrompt(source,seed,opts)
  }else{
    if(source.startsWith('{')||source.startsWith('```'))fail('Invalid scene/blueprint JSON. Check braces, commas and quotes.')
    const unsupported=detectUnsupportedPhysics(source)
    if(unsupported)fail(unsupported.reason)
    // Free-text prompts NEVER fall back to fixed keyword templates or silently replace the user's goal.
    res=buildLegacyPrompt(source,seed,opts)
  }
  const compareAgainst=isPastedJson?String(opts.comparePrompt||'').trim():source
  let coverage
  let claimReport=null
  if(isPastedJson&&compareAgainst){
    claimReport=verifyClaims(compareAgainst,res,res.scene,res.compiledGoal)
    const items=[]
    if(!claimReport.hasClaims){
      items.push({
        text:'This answer was not checked against your sentence',
        kind:'info',
        status:'unchecked',
        detail:'Ask your assistant to include a "claims" array so Afterimage can verify every phrase, count, size, distance, and placement.',
      })
      if(claimReport.uncoveredNumbers.length){
        items.push({
          text:'Unverified numbers: '+claimReport.uncoveredNumbers.join(', '),
          kind:'count',
          status:'not_understood',
          detail:'No verified claim covers these numbers from your sentence.',
        })
      }
      if(claimReport.uncoveredWords.length){
        items.push({
          text:'Unverified words: '+claimReport.uncoveredWords.join(', '),
          kind:'object',
          status:'not_understood',
          detail:'No verified claim covers these words from your sentence.',
        })
      }
      for(const gc of claimReport.goalContradictions){
        items.push({text:'Goal: "'+claimReport.goalText+'"',kind:'goal',status:'not_understood',detail:gc})
      }
    }else{
      const order={mismatch:0,unchecked:1,matches:2}
      const label={mismatch:'not_understood',unchecked:'unchecked',matches:'built'}
      const rows=[...claimReport.claims,...claimReport.unchecked].sort((a,b)=>order[a.status]-order[b.status])
      for(const c of rows)items.push({text:c.summary,kind:'claim',status:label[c.status],detail:[...c.reasons,...c.notes].join('; ')})
      const goal=claimReport.goalCheck
      for(const gc of claimReport.goalContradictions)items.push({text:'Goal contradiction',kind:'goal',status:'not_understood',detail:gc})
      if(goal.status==='unchecked')items.push({text:'Goal not confirmed',kind:'goal',status:'unchecked',detail:goal.detail})
      if(goal.status==='matches')items.push({text:'Goal: "'+claimReport.goalText+'"',kind:'goal',status:'built',detail:goal.detail})
      if(goal.status==='none')items.push({text:'Your sentence has no goal',kind:'goal',status:'assumed',detail:'The answer chose: '+goal.lines.join(' · ')})
      for(const r of claimReport.remarks)items.push({text:r,kind:'object',status:'assumed',detail:'Check that this is what you meant'})
      for(const a of (res.assumptions||[])){
        items.push({text:a,kind:'object',status:'assumed',detail:'Declared in scene assumptions'})
      }
    }
    coverage={
      items,
      comparedWithPrompt:true,
      hasUnbuilt:claimReport.hasUnbuilt,
      state:claimReport.state,
      notChecked:claimReport.notChecked,
      goalChanged:claimReport.goalContradictions.some(g=>/^Goal changed/i.test(g)),
      userGoal:claimReport.goalText||'',
      builtGoal:res.goal||'',
      summary:claimReport.summary,
      mode:claimReport.mode,
    }
  }else{
    coverage=buildCoverageReport(compareAgainst,{
      ...res,
      comparedWithPrompt:Boolean(compareAgainst),
      isPastedJson,
    })
  }
  // For typed free-text, never allow a changed goal at all; for pasted JSON compared against a user sentence,
  // keep the preview visible with blocking claim/goal flags so the user can inspect & repair!
  if(!isPastedJson&&coverage.goalChanged){
    fail('Could not keep your goal sentence verbatim (“'+coverage.userGoal+'”). Edit the scene or goal so every referenced object exists.')
  }
  res.world.context??=emptyContext()
  res.world.context.extensions??={}
  res.world.context.extensions.builder??={source:compareAgainst||source,goal:res.goal,actor:res.world.items[res.actor]?.id}
  res.world.context.extensions.builder.coverage=coverage
  if(claimReport)res.world.context.extensions.builder.claimReport=claimReport
  res.coverage=coverage
  res.claimReport=claimReport
  res.isPastedJson=isPastedJson
  return res
}
