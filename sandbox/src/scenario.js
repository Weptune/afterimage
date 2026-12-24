// Parse to numeric, inspectable tests. No code, controller values or trajectories
// are generated from the user's text.
import {vocabulary,parseGoal,describe,compileStructuredChecks} from './language.js'

const clean=s=>s.toLowerCase().replace(/[_-]/g,' ').replace(/\s+/g,' ').trim()
const bare=s=>clean(s).replace(/^(the|a|an) /,'')
const distance=String.raw`(\d*\.?\d+)\s*(mm|millimet(?:er|re)s?|cm|centimet(?:er|re)s?|m|met(?:er|re)s?)`
const pattern=s=>new RegExp('^'+s.replace('DIST',distance)+'$')
const metres=(n,u)=>Number(n)/(u==='mm'||u.startsWith('milli')?1000:u.startsWith('c')?100:1)
const fail=s=>{throw Error(s)}
const positive=x=>Number.isFinite(x)&&x>0?x:fail('Use a positive distance or time.')
const hex=g=>g?'#'+g.rgba.slice(0,3).map(v=>Math.max(0,Math.min(255,Math.round(v*255))).toString(16).padStart(2,'0')).join(''):null

export function nativeNames(m){
  const n=m.bodies.length,g=m.geoms.length
  const items=m.bodies.slice(1).map((b,k)=>{
    const shape=m.geoms.find(x=>x.body===k+1&&x.rgba[3]>0)
    return {name:b.name,kind:shape?.kind==='sphere'?'Ball':shape?.kind||'body',color:hex(shape)}
  })
  const resolve=vocabulary({items})
  const objects=items.map((o,i)=>({id:i+1,label:'#'+(i+1)+' '+o.name}))
  const points=[]
  m.geoms.forEach((x,i)=>{
    const name=x.name|| (x.kind==='plane'?'floor':'')
    if(name)points.push({id:n+i,name,type:'geom'})
  })
  m.sites.forEach((x,i)=>{if(x.name)points.push({id:n+g+i,name:x.name,type:'site'})})
  function find(text){
    const word=bare(text)
    const explicit=word.match(/^(site|geom) (.+)$/)
    const matches=points.filter(x=>explicit?x.type===explicit[1]&&bare(x.name)===explicit[2]:bare(x.name)===word)
    if(!explicit){
      try{return resolve(text.replace(/\b(red|orange|yellow|green|teal|blue|purple|pink|gray|black|white) one$/,'$1 object'))+1}catch(e){
        if(!matches.length||e.message.startsWith('Which'))throw e
      }
    }
    if(matches.length!==1)fail('Specify a unique body, geom or site for “'+text+'”.')
    return matches[0].id
  }
  const name=i=>i===0?'Robot':i<n?objects[i-1].label:
    points.find(p=>p.id===i).type+' '+points.find(p=>p.id===i).name
  return {find,name,objects,points}
}

function scalar(label,rows){
  const matches=rows.flatMap((r,i)=>bare(r.name)===bare(label)?[i]:[])
  if(matches.length!==1)fail('Use a unique name for “'+label+'”.')
  return matches[0]
}

export function compileScenario(input,source){
  if(source.engine==='rapier'){
    // A world can carry checks written with its goal. They hold until the user changes the goal's words.
    const built=source.world.context?.extensions?.builder
    const checks=source.goalChecks??(built?.goalChecks?.length&&String(input).trim()===String(built.goal??'').trim()?built.goalChecks:null)
    if(Array.isArray(checks)&&checks.length)return compileStructuredChecks(checks,source.world,source.actor)
    const goal=parseGoal(input,source.world,source.actor,source.lookup)
    return {goal,lines:goal.rules.map(r=>describe(r,source.world.items))}
  }
  if(source.engine!=='mujoco')fail('No scenario adapter for this runtime.')
  const m=source.model
  const {find,name}=source.names??nativeNames(m)
  let text=input.trim().toLowerCase().replace(/[.?!]+$/,'').replace(/[’]/g,"'").replace(/\s+/g,' ')
    .replace(/^(?:(?:please|can you|could you|i want you to|find a way to|find actions to|find a sequence of actions to) )+/,'')
    .replace(/^(?:use the (?:arm|robot) to |(?:make|get) the robot (?:to )?)/,'')
    .replace(/^find (?:an? )?(?:sequence of )?(?:arm )?(?:actions?|movements?) (?:that (?:will )?|to )/,'')
    .replace(/^i want (.+?) to /,'make $1 ')
    .replace(/^knocks /,'knock ').replace(/^moves /,'move ').replace(/^pushes /,'push ')
    .replace(/^(?:make|get) (.+?) (?:to )?(move|end up|finish|end|topple)( |$)/,(_,a,v,gap)=>(v==='end up'?'finish':v)+' '+a+gap)
    .replace(/^(.+?) (?:should |must )?(?:moves|travels) (?=\d)/,'move $1 ')
    .replace(/^(.+?) (?:should |must )?(?:ends up|end up) /,'finish $1 ')
    .replace(/\b(near|close to|next to) (?!zero\b)/g,'within 10 cm of ')
    .replace(/^(never touch|never hit|don't hit|do not touch) /,'avoid ')
    .replace(/\b(stay clear of|avoid touching|avoid hitting)\b/g,'avoid')
    .replace(/\s+(?:(?:and|but|while) )?(?:without (?:ever )?(?:hitting|touching|contacting|colliding with)|avoiding|avoid) /g,' and avoid ')
    .replace(/[,;]\s*(?:and )?/g,' and ').replace(/ and then /g,' then ').replace(/ and and /g,' and ')
  if(!text||text.length>320)fail('Describe one outcome in up to 320 characters.')
  const pieces=text.split(/ (then|and|before) /)
  if(pieces.length>11)fail('Use at most six conditions.')
  const rules=[],lines=[]
  const unit=x=>String(+x.toFixed(6))+' m'
  function contact(a,b,avoid,deadline){
    if(a===b||a>=m.bodies.length+m.geoms.length||b>=m.bodies.length+m.geoms.length)
      fail('A contact needs two different bodies or collision geoms. Use proximity for sites.')
    if(!a&&!m.driven.length)fail('Name both objects for this contact, e.g. “Body 1 touches Body 2”.')
    if(!a&&m.driven.includes(b))fail('Name both bodies when the target is a controlled link.')
    return [{kind:avoid?'avoid':'touch',a,b,...(deadline?{deadline}:{})},
      name(a)+(avoid?' must never touch ':' first touches ')+name(b)+(deadline?' by '+deadline+' s':'')]
  }
  for(let i=0;i<pieces.length;i+=2){
    const ordered=['before','then'].includes(pieces[i-1])
    let part=pieces[i].trim(),match,rule,line
    const timed=part.match(/ (?:within|by|in under) (\d*\.?\d+)\s*(?:s|seconds?|secs?)$/)
    const deadline=timed?positive(+timed[1]):null
    if(timed)part=part.slice(0,timed.index)
    const subject=s=>/^(?:the )?robot$/.test(s)?0:find(s)
    if((match=/^(?:avoid|without touching) (.+)$/.exec(part))){
      ;[rule,line]=contact(0,find(match[1]),true)
    }else if((match=/^(?:hit|touch|strike|bump into|collide with|contact) (.+?)(?: with (.+))?$/.exec(part))){
      ;[rule,line]=contact(match[2]?subject(match[2]):0,find(match[1]),false,deadline)
    }else if((match=/^(?:(?:make|get|have) )?(.+?) (?:must |should |to )?(?:never |must not |does not )?(touch(?:es)?|hits?|contacts?|collides? with) (.+)$/.exec(part))){
      ;[rule,line]=contact(subject(match[1]),find(match[3]),/ (never|must not|does not) /.test(part),deadline)
    }else if((match=pattern('(?:move|push|slide|displace|raise|lift|lower) (?!.* to )(.+?) (?:by )?(?:(at least|exactly|about) )?DIST(?: (up|down|forward|backward|left|right|along [+-]?[xyz]))?').exec(part))){
      const a=find(match[1]),value=positive(metres(match[3],match[4]))
      const direction=match[5]||(/^(lift|raise) /.test(part)?'up':part.startsWith('lower ')?'down':'')
      const axis=({up:3,down:-3,forward:1,backward:-1,left:2,right:-2})[direction]||
        (direction?('xyz'.indexOf(direction.at(-1))+1)*(direction.includes('-')?-1:1):0)
      const minimum=match[2]==='at least'
      rule={kind:minimum?'move':'displace',a,value,axis}
      const target=minimum?'≥ '+unit(value):unit(value)+' ± '+unit(Math.min(.01,value*.1))
      line='Finish '+name(a)+' '+target+(axis?' along '+(axis<0?'−':'+')+'XYZ'[Math.abs(axis)-1]:' from its start (3D)')
    }else if((match=/^(?:move|push|displace) (?!.*(?: within | to )|joint )(.+)$/.exec(part))){
      const a=find(match[1])
      rule={kind:'move',a,value:.05,axis:0}
      line='Finish '+name(a)+' ≥ 5 cm from its start (3D)'
    }else if((match=/^(?:knock over|topple|tip over|knock down|knock) (.+?)(?: over| down)?$/.exec(part))){
      const a=find(match[1])
      if(a>=m.bodies.length)fail('Name the body to topple.')
      rule={kind:'topple',a,value:60}
      line='Finish with '+name(a)+' tilted ≥ 60° from its initial local Z axis'
    }else if((match=pattern('(?:keep|leave) (.+?) (?:still|in place|within DIST of (?:its )?(?:start|starting position))').exec(part))){
      const a=find(match[1]),value=match[2]?positive(metres(match[2],match[3])):.01
      rule={kind:'still',a,value}
      line=name(a)+' never moves more than '+unit(value)+' from start'
    }else if((match=pattern('(?:bring|put|place|get|finish|end|move|push|reach|keep) (.+?) (?:to )?within DIST of (.+)').exec(part))||
             (match=pattern('(.+?) (?:finishes|ends|must end|should finish) within DIST of (.+)').exec(part))){
      const a=find(match[1]),b=find(match[4]),value=positive(metres(match[2],match[3]))
      if(a===b)fail('Choose two different points.')
      const kind=part.startsWith('keep ')?'stayNear':part.startsWith('reach ')?'reach':'near'
      rule={kind,a,b,value}
      line=name(a)+' '+({near:'finishes',stayNear:'always stays',reach:'comes'})[kind]+' within '+unit(value)+' of '+name(b)+' (origins)'
    }else if((match=pattern('(?:keep|hold|finish|end|raise|lift) (.+?) (above|below) DIST').exec(part))){
      const a=find(match[1]),value=+metres(match[3],match[4]),sign=match[2]==='above'?1:-1
      const always=/^(keep|hold) /.test(part)
      rule={kind:'height',a,value,sign,always}
      line=name(a)+(always?' stays ':' finishes ')+match[2]+' '+unit(value)+' (Z)'
    }else if((match=/^(?:set|turn|rotate|bend|move|extend) (?:joint )?(.+?) to (-?\d*\.?\d+)\s*(degrees?|deg|°|rad(?:ians?)?|m|cm|mm)$/.exec(part))){
      const a=scalar(match[1],m.joints),joint=m.joints[a],angle=joint.kind==='hinge'
      if(!['hinge','slide'].includes(joint.kind)||angle===['cm','m','mm'].includes(match[3]))fail('Hinges need degrees or radians. Slides need a distance.')
      const value=angle?+match[2]*(match[3].startsWith('rad')?1:Math.PI/180):metres(match[2],match[3])
      const tolerance=angle?Math.PI/36:.01
      rule={kind:'joint',a,value,tolerance}
      line='Finish '+joint.name+' at '+(angle?+(value*180/Math.PI).toFixed(3)+'° ± 5°':unit(value)+' ± 1 cm')
    }else if((match=/^(keep|finish|end) sensor (.+?) (above|below) (-?\d*\.?\d+)$/.exec(part))){
      const a=scalar(match[2],m.sensors)
      if(m.sensors[a].size!==1)fail('Choose a scalar sensor.')
      rule={kind:'sensor',a,value:+match[4],sign:match[3]==='above'?1:-1,always:match[1]==='keep'}
      line=part+' (native units)'
    }else fail('I could not measure “'+part+'”. Try a suggested goal or insert a body number.')
    if(deadline&&rule.kind!=='touch')fail('Use a deadline with a touch or hit.')
    if(ordered){
      if(rule.kind!=='touch'||rules.at(-1)?.kind!=='touch')fail('Use “then” between two contact events.')
      const prev=rules.at(-1)
      if((prev.a===rule.a&&prev.b===rule.b)||(prev.a===rule.b&&prev.b===rule.a))
        fail('Ordered goals compare first contacts. Choose two different pairs.')
      rule.after=rules.length-1
      line='Then '+line
    }
    if(rule.kind==='touch'||rule.kind==='avoid'){
      if(rules.some(r=>['touch','avoid'].includes(r.kind)&&r.kind!==rule.kind&&
        ((rule.a===r.a&&rule.b===r.b)||(rule.a===r.b&&rule.b===r.a))))fail('Cannot both touch and avoid the same target.')
    }
    rules.push(rule);lines.push(line)
  }
  return {goal:{rules},lines}
}
