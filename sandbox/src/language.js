// The grammar produces a small list of inspectable tests, never executable text.
import {resolveLiveApertures,checkOpeningClearance} from './apertures.js'
const words=['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve']
const norm=s=>s.toLowerCase().replace(/[_-]+/g,' ').replace(/(^|\s)0+(\d)/g,'$1$2')
  .replace(/\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/g,w=>words.indexOf(w))
  .replace(/\s+/g,' ').trim()
const bare=s=>norm(s).replace(/^(?:the|a|an) /,'')
const clean=s=>s.replaceAll('_',' ')
const number=/(\d*\.?\d+)/.source
const unit=/\s*(cm|centimet(?:er|re)s?|m|met(?:er|re)s?)/.source
const meters=(value,unit)=>Number(value)/(unit.startsWith('c')?100:1)
const distancePattern=new RegExp('^(?:travel|go|roll|move forward|fly|rise|jump|reach a height of) (?:at least )?'+number+unit+'(?: away| high| horizontally)?$')
const nearPattern=new RegExp('^(?:end up|end|finish|land) (?:within '+number+unit+' of|near|next to) (.+)$')
const movePattern=new RegExp('^(.+?) (?:by )?(?:at least )?'+number+unit+'$')
const hitPattern=/^(?:hit|hits|hitting|touch|touches|touching|reach|reaches|strike|strikes|contact|contacting|collide with|collides with|bounce off|bounces off|bump into|knock into) (.+)$/
const avoidPattern=/^(?:avoid|avoiding|miss|misses|skip|do not hit|don't hit|stay clear of|steer clear of|without|never hit) (?:(?:hitting|touching|striking|contacting|colliding with|bumping into|hit|touch) )?(.+)$/
function fail(message){throw Error(message)}
const effectLabel=o=>o.name??({rope:'rope',spring:'spring',hinge:'hinge',slider:'slider',fixed:'joint',spherical:'joint'}[o.type]??o.id)
// Goals about ropes and joints. `targets` lists the bodies to aim the search at.
function brokenRule(world,ids,actor,extra={}){
  const s=world.systems??{},all=[...(s.links??[]),...(s.joints??[])],index=new Map(world.items.map((o,i)=>[o.id,i]))
  const rows=ids.map(id=>all.find(o=>o.id===id))
  for(const o of rows){
    if(o.breakForce===undefined&&o.breakTorque===undefined&&!(s.triggers??[]).some(t=>t.do.some(d=>d.action==='break'&&d.target===o.id)))
      fail('The '+effectLabel(o)+' has no break limit, so it can never break. Give it a breakForce in newtons.')
  }
  const targets=[...new Set(rows.flatMap(o=>[index.get(o.a),index.get(o.b)]))].filter(i=>i!==actor&&world.items[i].dynamic)
  return {kind:'broken',links:ids,label:rows.length===1?effectLabel(rows[0]):'any of '+rows.length+' joints',count:1,targets,...extra}
}
function triggerRule(world,ref,actor,extra={}){
  const list=world.systems?.triggers??[],q=bare(String(ref??'')),items=world.items
  if(!list.length)fail('This world has no button or trigger.')
  const part=t=>t.when.type==='touch'?items.findIndex(o=>o.id===t.when.target):-1
  const labels=t=>[t.id,t.name,part(t)>=0?items[part(t)].name:null].filter(Boolean).map(bare)
  let hits=list.filter(t=>labels(t).includes(q))
  if(!hits.length&&/^(?:button|switch|plate|pressure plate|trigger|zone|lever)$/.test(q))hits=list.length===1?list:list.filter(t=>labels(t).some(l=>l.split(' ').includes(q.split(' ').at(-1))))
  if(!hits.length)return null
  if(hits.length>1)fail('Which “'+ref+'”? There are '+hits.length+' triggers: '+hits.slice(0,4).map(t=>t.name??t.id).join(', ')+'.')
  const t=hits[0],on=part(t),by=t.when.body===undefined?-1:items.findIndex(o=>o.id===t.when.body)
  return {kind:'triggered',trigger:t.id,label:t.name??(on>=0?items[on].name:t.id),targets:on>=0&&on!==actor?[on]:[],...(by>=0?{by}:{}),
    ...(t.when.type==='zone'?{zone:{center:t.when.center,size:t.when.size}}:{}),...extra}
}
const onTop=(a,b)=>Math.abs((a.pos[1]-a.size[1]/2)-(b.pos[1]+b.size[1]/2))<.03&&[0,2].every(k=>Math.abs(a.pos[k]-b.pos[k])<(a.size[k]+b.size[k])/2)
function staysRule(world,subjects,seconds,c={}){
  for(const i of subjects)if(!world.items[i].dynamic)fail(world.items[i].name+' is fixed, so it always stays up.')
  if(!(seconds>0&&seconds<=10))fail('Use between 0 and 10 seconds.')
  return {kind:'stays',subjects,seconds,drop:c.drop??.1,lean:c.lean??30,deadline:seconds}
}
function waterRule(world,kind,subject,actor){
  const volumes=world.systems?.water??[]
  if(!volumes.length)fail('This world has no water, so nothing can '+(kind==='floats'?'float':'sink')+'.')
  if(!world.items[subject].dynamic)fail(world.items[subject].name+' is fixed and cannot '+(kind==='floats'?'float':'sink')+'.')
  // The search aims at bodies, so send the launch object towards whatever is nearest the water.
  const far=o=>Math.hypot(...o.pos.map((v,k)=>v-volumes[0].center[k]))
  const mark=world.items.map((_,i)=>i).filter(i=>i!==actor).sort((a,b)=>far(world.items[a])-far(world.items[b]))[0]
  return {kind,subject,targets:subject!==actor?[subject]:mark===undefined?[]:[mark],water:{center:volumes[0].center,size:volumes[0].size}}
}
function findLinks(world,text){
  const s=world.systems??{},all=[...(s.links??[]),...(s.joints??[])],q=bare(text)
  const named=all.filter(o=>o.id===text||norm(o.id)===q||o.name&&bare(o.name)===q)
  if(named.length)return named.map(o=>o.id)
  const pins=all.filter(o=>norm(o.id).startsWith(q+' pin '))
  if(pins.length)return pins.map(o=>o.id)
  const word=q.replace(/s$/,''),types={rope:['rope'],string:['rope'],cord:['rope'],cable:['rope'],spring:['spring'],hinge:['hinge'],
    joint:['hinge','spherical','fixed','slider'],weld:['fixed'],glue:['fixed'],bond:['fixed']}[word]
  const found=types?all.filter(o=>types.includes(o.type)):word==='chain'?all.filter(o=>/ pin \d+$/.test(norm(o.id))):[]
  if(!found.length)return null
  if(found.length>1&&word!=='chain'&&!q.endsWith('s'))
    fail('Which “'+text+'”? There are '+found.length+': '+found.slice(0,4).map(effectLabel).join(', ')+'.')
  return found.map(o=>o.id)
}
function color(hex){
  if(!hex)return ''
  const [r,g,b]=hex.slice(1).match(/../g).map(s=>parseInt(s,16))
  const m=Math.max(r,g,b),d=m-Math.min(r,g,b)
  if(d<30)return m<75?'black':m>205?'white':'gray'
  const h=((m===r?(g-b)/d:m===g?2+(b-r)/d:4+(r-g)/d)*60+360)%360
  return h<13||h>=345?'red':h<41?'orange':h<68?'yellow':h<160?'green':h<190?'teal':h<254?'blue':h<295?'purple':'pink'
}
function solidColor(asset){
  const colors=new Set()
  asset?.model.traverse(o=>{
    if(!o.isMesh)return
    for(const m of [o.material].flat())colors.add(m?.color&&!m.map&&!m.vertexColors?'#'+m.color.getHexString():null)
  })
  return colors.size===1?[...colors][0]:null
}
export function vocabulary(world,assets){
  const exact=new Map(),aliases=new Map()
  function add(map,key,id){
    if(!key)return
    if(!map.has(key))map.set(key,new Set())
    map.get(key).add(id)
  }
  world.items.forEach((o,i)=>{
    const name=bare(o.name),kind=o.kind.toLowerCase(),shade=color(o.color||solidColor(assets?.get(o.asset)))
    add(exact,name,i)
    if(shade)add(aliases,shade+' '+name,i)
    const terms=new Set([kind,...name.split(' ').filter(x=>/^[a-z]{3,}$/.test(x))])
    if(kind==='ball')terms.add('sphere')
    if(kind==='box'){terms.add('block');terms.add('cube')}
    for(const term of terms){
      add(aliases,term,i)
      if(shade)add(aliases,shade+' '+term,i)
    }
    if(shade)add(aliases,shade+' object',i)
  })
  return text=>{
    let name=bare(text)
    const posMatch=name.match(/^(last|middle|center|centre) (.+)$/)
    if(posMatch){
      const base=posMatch[2]
      const pool=exact.get(base)||aliases.get(base)
      if(!pool||!pool.size)fail('No match for “'+text+'”. Use an object name or insert its # number.')
      const arr=[...pool]
      if(posMatch[1]==='last')return arr[arr.length-1]
      const xs=arr.map(i=>world.items[i].pos?.[0]??0)
      const zs=arr.map(i=>world.items[i].pos?.[2]??0)
      const axis=(Math.max(...zs)-Math.min(...zs))>(Math.max(...xs)-Math.min(...xs))?2:0
      arr.sort((a,b)=>(world.items[a].pos?.[axis]??0)-(world.items[b].pos?.[axis]??0))
      if(arr.length%2===0&&arr.length>1){
        fail('Which middle “'+base+'”? There are '+arr.length+' ('+arr.slice(0,4).map(i=>'#'+(i+1)+' '+world.items[i].name).join(', ')+'). Pick one by number.')
      }
      return arr[Math.floor(arr.length/2)]
    }
    const ord=name.match(/^(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth) (.+)$/)
    if(ord)name=ord[2]+' '+('first second third fourth fifth sixth seventh eighth ninth tenth'.split(' ').indexOf(ord[1])+1)
    if(/^#\d+$/.test(name)&&world.items[Number(name.slice(1))-1])return Number(name.slice(1))-1
    const ids=exact.get(name)||aliases.get(name)
    if(!ids)fail('No match for “'+text+'”. Use an object name or insert its # number.')
    if(ids.size>1)fail('Which “'+text+'”? Try '+[...ids].slice(0,4).map(i=>'#'+(i+1)+' '+world.items[i].name).join(', ')+'.')
    return [...ids][0]
  }
}

export function parseGoal(input,world,selected,resolve=vocabulary(world)){
  const items=world.items
  const apertures=resolveLiveApertures(world)
  const envKind=world.context?.extensions?.builder?.blueprint?.environment?.kind??null
  let text=norm(input.trim().replace(/[.?!]+$/,'').replace(/[’]/g,"'"))
    .replace(/^(?:please |can you |could you |i want (?:you to |to )?|find (?:a|every) way to )+/,'')
    .replace(/^(?:send|shoot|throw|launch) (.+?) at (.+)$/, 'make $1 hit $2')
  if(!text)fail('Describe an outcome first.')
  if(/-\s*\d+(?:\.\d+)?\s*(?:cm|m|s)\b/i.test(input))fail('Use a positive distance or time.')

  // Strictly resolve named aperture or kind-filtered plural list.
  // Reject absent, mismatched-environment, ambiguous, or deleted/invalidated openings!
  function resolveApertures(phrase){
    const raw=phrase.trim()
    const q=bare(raw).replace(/\s+opening$/,'')
    if(!apertures.length)fail('No named doorway, opening, arch or tunnel exists in this world for “'+raw+'”.')
    const validList=apertures.filter(a=>a.valid!==false)
    const avail=validList.length?validList.map(a=>a.name).join(', '):'none (deleted or out of alignment)'
    const checkValid=list=>{
      const bad=list.find(a=>a.valid===false)
      if(bad)fail(bad.invalidReason)
      return list.map(a=>a.id)
    }
    // Exact name match first (e.g. "Doorway", "Doorway 1", "Opening 2", "Arch", "Tunnel")
    const exact=apertures.filter(a=>bare(a.name)===q)
    if(exact.length===1)return checkValid(exact)
    if(exact.length>1)fail('Ambiguous opening “'+raw+'”. Specify one by exact name: '+exact.map(a=>a.name).join(', ')+'.')

    // Kind-filtered plurals and environment routes
    if(/^(?:maze|corridor)$/.test(q)){
      const openings=apertures.filter(a=>a.kind==='opening')
      if(!openings.length||(envKind&&!['maze','corridor'].includes(envKind)))
        fail('No maze openings exist in this world. Available: '+avail+'.')
      return checkValid(openings)
    }
    if(/^(?:all openings|openings)$/.test(q)){
      const openings=apertures.filter(a=>a.kind==='opening')
      if(openings.length<2)
        fail('“'+raw+'” requires multiple maze/corridor openings. Available: '+avail+'.')
      return checkValid(openings)
    }
    if(/^(?:all doorways|doorways|all doors|doors)$/.test(q)){
      const doors=apertures.filter(a=>a.kind==='doorway')
      if(doors.length<2)
        fail(doors.length===1
          ?'This world has only 1 doorway ('+doors[0].name+'). Use “doorway” instead of “'+raw+'”.'
          :'No doorways exist in this world. Available: '+avail+'.')
      return checkValid(doors)
    }
    if(/^(?:all arches|arches)$/.test(q)){
      const arches=apertures.filter(a=>a.kind==='arch')
      if(arches.length<2)fail('“'+raw+'” requires multiple arches. Available: '+avail+'.')
      return checkValid(arches)
    }
    // Documented singular aliases (doorway, arch, tunnel, opening, hoop, pocket, goal)
    const aliasKind={door:'doorway',doorway:'doorway',arch:'arch',archway:'arch',tunnel:'tunnel',opening:'opening',hoop:'hoop',basket:'hoop',rim:'hoop',pocket:'pocket',goal:'goal',net:'goal'}[q]
    if(aliasKind){
      const byKind=apertures.filter(a=>a.kind===aliasKind)
      if(byKind.length===1)return checkValid(byKind)
      if(byKind.length>1)fail('Which '+q+'? Specify '+byKind.map(a=>a.name).join(', ')+' or use the plural form.')
      fail('No '+q+' exists in this world. Available: '+avail+'.')
    }
    fail('No opening matching “'+raw+'”. Available: '+avail+'.')
  }

  function extractClauseRoutes(clauseText){
    const found=[]
    let out=clauseText
    out=out.replace(/\s+(?:and |while |but )?(?:never (?:enter(?:ing)?|go(?:ing)?|pass(?:ing)?|travel(?:ing|ling)?) (?:through |into )?|without ever (?:entering|going|passing|traveling|travelling) (?:through |into )?)([^,;]+?)(?=\s+(?:without|avoid|avoiding|never|within|by|$)|$)/g,(_,ap)=>{
      found.push({kind:'avoidAperture',scope:'always',apertures:resolveApertures(ap),label:ap.trim()})
      return ''
    })
    out=out.replace(/\s+(?:and |while |but )?without (?:going|passing|traveling|travelling) through ([^,;]+?)(?=\s+(?:without|avoid|avoiding|never|within|by|$)|$)/g,(_,ap)=>{
      found.push({kind:'avoidAperture',scope:'beforeHit',apertures:resolveApertures(ap),label:ap.trim()})
      return ''
    })
    out=out.replace(/\s+(?:going |passing |falling |dropping )?(?:through|into) ([^,;]+?)(?=\s+(?:without|avoid|avoiding|never|within|by|$)|$)/g,(m,ap)=>{
      // Only consume "into <ap>" if <ap> actually matches a known aperture name/alias (otherwise leave e.g. "bump into wall")!
      if(/\binto\b/.test(m)){
        const q=bare(ap).replace(/\s+opening$/,'')
        const isAp=apertures.some(a=>bare(a.name)===q||a.kind===q)||['hoop','basket','pocket','goal','net','doorway','tunnel','arch'].includes(q)
        if(!isAp)return m
      }
      found.push({kind:'through',apertures:resolveApertures(ap),label:ap.trim()})
      return ''
    })
    return {text:out.replace(/\s+/g,' ').trim(),routes:found}
  }

  let actor=selected
  const setActor=s=>{
    // "The ball" can be the chosen football.
    const word=bare(s),own=selected!=null&&items[selected]?.pieces&&!items.some(o=>bare(o.name).split(' ').includes(word))&&bare(items[selected].name).split(' ').some(w=>w.endsWith(word))
    actor=own?selected:resolve(s)
    if(!items[actor].dynamic)fail('Choose a movable launch object. '+items[actor].name+' is fixed.')
  }
  // Resolve a container cavity for "Finish inside <bucket/bin/container>" goals
  function resolveContainer(raw){
    const q=bare(raw).replace(/\s+(?:interior|inside|cavity|volume)$/,'')
    const apMatch=apertures.find(a=>a.valid!==false&&(bare(a.name)===q||a.kind===q||(q==='bucket'&&/bucket|bin|container/i.test(a.name))||bare(a.name).includes(q)))
    if(apMatch){
      let yMin=apMatch.yMin, yMax=apMatch.yMax
      if(apMatch.axis===1&&yMax-yMin<0.25&&apMatch.kind!=='hoop'){
        yMin=Math.max(0,Math.min(yMin,0.02))
      }
      return {name:apMatch.name,bounds:{xMin:apMatch.xMin,xMax:apMatch.xMax,yMin,yMax,zMin:apMatch.zMin,zMax:apMatch.zMax}}
    }
    // Something hollow that was read from a model, such as a mug. The space inside moves with it.
    const hollow=items.flatMap((o,i)=>o.cavity&&i!==actor&&(bare(o.name)===q||bare(o.name).split(' ').includes(q))?[i]:[])
    const exact=hollow.filter(i=>bare(items[i].name)===q)
    if(hollow.length===1||exact.length===1){
      const target=exact.length===1?exact[0]:hollow[0],o=items[target],[x,y,z]=o.cavity.map((v,k)=>v*o.size[k]),[px,py,pz]=o.pos
      return {name:o.name,target,cavity:[x,y,z],bounds:{xMin:px-x,xMax:px+x,yMin:py+y,yMax:py+o.size[1]/2,zMin:pz-z,zMax:pz+z}}
    }
    const members=items.filter(o=>!o.dynamic&&bare(o.name).split(' ').includes(q))
    if(members.length>=2){
      let xMin=Infinity,xMax=-Infinity,yMin=Infinity,yMax=-Infinity,zMin=Infinity,zMax=-Infinity
      for(const o of members){
        xMin=Math.min(xMin,o.pos[0]-o.size[0]/2); xMax=Math.max(xMax,o.pos[0]+o.size[0]/2)
        yMin=Math.min(yMin,o.pos[1]-o.size[1]/2); yMax=Math.max(yMax,o.pos[1]+o.size[1]/2)
        zMin=Math.min(zMin,o.pos[2]-o.size[2]/2); zMax=Math.max(zMax,o.pos[2]+o.size[2]/2)
      }
      const insetX=Math.min(0.08,(xMax-xMin)*0.12), insetZ=Math.min(0.08,(zMax-zMin)*0.12)
      return {
        name:raw.trim().replace(/^the /i,''),
        bounds:{xMin:xMin+insetX,xMax:xMax-insetX,yMin,yMax,zMin:zMin+insetZ,zMax:zMax-insetZ},
      }
    }
    return null
  }
  function checkClearanceFor(apIds){
    const actorItem=items[actor]
    for(const apId of apIds){
      const ap=apertures.find(a=>a.id===apId)
      const clr=checkOpeningClearance(ap,actorItem,world)
      if(!clr.ok)fail(clr.reason)
    }
  }
  function inferSupport(subjectIdx){
    const subj=items[subjectIdx]
    const subjBottom=subj.pos[1]-subj.size[1]/2
    let best=-1,bestTop=-Infinity
    for(let i=0;i<items.length;i++){
      if(i===subjectIdx)continue
      const o=items[i]
      const top=o.pos[1]+o.size[1]/2
      if(top<subjBottom-.14||top>subjBottom+.09)continue
      const dx=Math.abs(subj.pos[0]-o.pos[0]),dz=Math.abs(subj.pos[2]-o.pos[2])
      if(dx<=o.size[0]/2+subj.size[0]/2+.12&&dz<=o.size[2]/2+subj.size[2]/2+.12&&top>bestTop){
        best=i;bestTop=top
      }
    }
    return best
  }
  function inferGap(){
    const actorItem=items[actor]
    const plats=items.filter(o=>!o.dynamic&&o.pos[1]+o.size[1]/2>=.22&&Math.max(o.size[0],o.size[2])>=.6)
    for(const axis of [0,2]){
      const spans=plats.map(o=>({
        min:o.pos[axis]-o.size[axis]/2,
        max:o.pos[axis]+o.size[axis]/2,
        other:o.pos[axis===0?2:0],
        otherHalf:o.size[axis===0?2:0]/2,
        top:o.pos[1]+o.size[1]/2,
      })).filter(s=>Math.abs(s.other-actorItem.pos[axis===0?2:0])<=s.otherHalf+Math.max(1.2,actorItem.size[axis===0?2:0]))
      spans.sort((a,b)=>a.min-b.min)
      for(let i=0;i<spans.length-1;i++){
        const a=spans[i],b=spans[i+1]
        if(b.min-a.max>=.35){
          const ac=actorItem.pos[axis]
          const dir=ac<=a.max+.25?1:(ac>=b.min-.25?-1:1)
          return {kind:'crossGap',axis,gapMin:a.max,gapMax:b.min,groundY:0,dir}
        }
      }
    }
    fail('No gap between two elevated platforms or bridge sections found in this world.')
  }
  const withActor=text.match(/ (?:using|(?<!collide |collides |colliding )with) (.+)$/)
  if(withActor){
    setActor(withActor[1])
    text=text.slice(0,withActor.index)
  }
  const intoContainer=text.match(/^(?:get|put|drop|lob|throw|send|roll|putt|land) (.+?) (?:into|inside|in) (?:the )?(.+?)((?: (?:without|while|and|then|within|in under)\b|,).*)?$/)
  if(intoContainer){
    const cont=resolveContainer(intoContainer[2])
    if(cont){
      if(withActor)fail('Use a single launch object.')
      setActor(intoContainer[1])
      text='finish inside '+intoContainer[2]+(intoContainer[3]??'')
    }
  }
  const endIn=text.match(/^(finish|end up|end|land|stop|come to rest|stay|go|fall|drop) (?:in|into) (?:the )?(.+?)((?: (?:without|while|and|then)\b|,).*)?$/)
  if(endIn&&resolveContainer(endIn[2])?.cavity)text=(/^(?:stop|come)/.test(endIn[1])?'stop':'finish')+' inside '+endIn[2]+(endIn[3]??'')
  const swingOrPushInto=text.match(/^(?:swing|push|ram|slam) (.+?) into (?:the )?(.+)$/)
  if(swingOrPushInto&&!resolveContainer(swingOrPushInto[2])){
    if(withActor)fail('Use a single launch object.')
    setActor(swingOrPushInto[1])
    const rhs=swingOrPushInto[2].trim()
    const isPlural=/^(?:obstacles|walls|rails|targets|dominoes|dominos|bumpers|pins|blocks|boxes|balls|cups|mugs|cones|books|bottles|crates|cans)$/.test(rhs)
    text=(isPlural?'hit any ':'hit ')+rhs
  }
  const prefix=text.match(/^(?:use|launch|send|throw|roll|fire|shoot|make|get|have) (.+?) (?:to |so (?:it|that it) )?((?:hits?|reach(?:es)?|touch(?:es)?|collides?|bounce|strike|knock|topple|move|push|avoid|travel|fly|rise|jump|cross|leap|finish|end|land|roll|stop|drop|slide|snap|break|tear|sever|float|sink|press|trigger|activate|enter) .+|float|sink)$/)
  if(prefix&&!/^(?:make|get|have|keep) .+? (?:float|sink|stay|stand|remain|upright)/.test(text)){
    if(withActor)fail('Use a single launch object.')
    setActor(prefix[1])
    text=prefix[2]
  }else if(/^(?:get|fire|shoot|throw|launch|send|roll) .+? (?:to|at) .+$/.test(text)){
    const [,subject,destination]=text.match(/^(?:get|fire|shoot|throw|launch|send|roll) (.+?) (?:to|at) (.+)$/)
    if(withActor)fail('Use a single launch object.')
    setActor(subject)
    text='hit '+destination
  }else if(!/^(?:hit|strike|avoid|move|knock|topple|push|displace|touch|reach|bounce|collide|travel|jump|cross|leap|clear|roll|fly|finish|end|land|stop|come|rise|tip|bump|miss|skip|do|don't|stay|steer|without|never|contact|go|drop|slide|swing|shove|snap|break|tear|sever|float|sink|keep|press|trigger|activate|set|trip|step|enter) /.test(text)){
    const subject=text.match(/^(.+?) (?:should |must |to )?((?:hits?|touch(?:es)?|reaches|collides|knock|avoid|move|finish|travel|rise|jump|cross|end|land|stop|drop|slide) .+)$/)
    if(subject){setActor(subject[1]);text=subject[2]}
  }
  if(!items[actor]?.dynamic)fail('Select a dynamic launch object.')
  const rules=[]
  // Support standalone or compound route goals like "Throw the ball through the hoop" or "Score a goal without touching Goalkeeper"
  if(/^score (?:a |the )?goal\b/.test(text)&&apertures.some(a=>a.kind==='goal')){
    text=text.replace(/^score (?:a |the )?goal\b/,'go through the goal')
  }
  const pureRoute=text.match(/^(?:go|pass|throw|shoot|launch|send|drop|fall|roll|fly) (?:.+? )?(?:through|into) (.+)$/)
  if(pureRoute&&!hitPattern.test(text)&&!/\b(?:without|avoid|avoiding|never hit|do not hit|don't hit|and|then)\b/.test(text)&&!/^(?:knock|move|topple|avoid|finish|land|stop|travel|rise) /.test(text)){
    const apTry=extractClauseRoutes(' '+text)
    if(apTry.routes.length){
      for(const rr of apTry.routes){
        if(rr.kind==='through')checkClearanceFor(rr.apertures)
        const apObj=apertures.find(a=>a.id===rr.apertures[0])
        rr.boundKind='rollout'
        rr.expectedDir=apObj?.expectedDir??(apObj?.axis===1?-1:(Math.sign((apObj?.plane??0)-items[actor].pos[apObj?.axis??0])||1))
        rules.push(rr)
      }
      return {actor,rules}
    }
  }
  const pendingRoutes=[]
  let previous=-1,lastVerb='',hasRelay=false
  const pieces=text.replace(/[,;]\s*(?:and )?/g,' and ')
    .replace(/\s+(?:and |while |but )?(without (?!going |passing |traveling |travelling |ever )|avoiding |avoid |never hit |do not hit |don't hit )/g,' and $1')
    .replace(/ and while /g,' ')
    .replace(/ and and /g,' and ').replace(/ and then /g,' then ').split(/ (then|and|before) /)
  if(pieces.length>11)fail('Use up to six conditions at a time.')
  for(let k=0;k<pieces.length;k+=2){
    const ordered=['then','before'].includes(pieces[k-1])
    const extracted=extractClauseRoutes(pieces[k].trim())
    let part=extracted.text
    const clauseRoutes=extracted.routes
    if((!part||/^(?:go|pass|throw|shoot|launch|send|drop|fall|roll|fly)(?: (?:the |a )?.+)?$/.test(part)&&!hitPattern.test(part))&&clauseRoutes.length){
      for(const rr of clauseRoutes){
        const apObj=apertures.find(a=>a.id===rr.apertures[0])
        if(part){
          rr.boundKind='rollout'
          rr.expectedDir=apObj?.expectedDir??(apObj?.axis===1?-1:(Math.sign((apObj?.plane??0)-items[actor].pos[apObj?.axis??0])||1))
          rules.push(rr)
        }else{
          pendingRoutes.push({rr,ownerRule:null})
        }
      }
      continue
    }
    let deadline
    const timing=part.match(/ (?:within|in under|by) (\d*\.?\d+)\s*(s|sec|seconds?|secs)$/)
    if(timing){deadline=Number(timing[1]);part=part.slice(0,timing.index)}
    let clauseViaRaw=null
    const viaMatch=part.match(/ via (.+)$/)
    if(viaMatch){clauseViaRaw=viaMatch[1].trim();part=part.slice(0,viaMatch.index).trim()}
    let rule,match,pressed
    let pendingChain=null
    if(deadline===undefined&&(match=/^(?:keep )?(.+?) (?:stays?|stands?|remains?|standing)?(?: ?(?:up|upright|standing|in place))+ for (?:at least )?(\d*\.?\d+) ?(?:s|sec|seconds?)$/.exec(part))){
      const plural=match[1].match(/^(?:all |every )?(?:the )?(?:tower|stack|pile|blocks|boxes|crates|dominoes|pins|cans|cups)$/)
      const kind=plural&&match[1].replace(/^(?:all |every )?(?:the )?/,'').replace(/(?<=box)es$|(?<=domino)es$|s$/,'')
      const movable=items.flatMap((o,i)=>i!==actor&&o.dynamic?[i]:[])
      let group=plural?movable.filter(i=>norm(items[i].name).split(' ').includes(kind)):[resolve(match[1])]
      // A tower is what stands on something loose or carries it. A bell on a rope beside it is not part of it.
      if(!group.length&&/tower|stack|pile/.test(kind))group=movable.filter(i=>movable.some(j=>j!==i&&(onTop(items[i],items[j])||onTop(items[j],items[i]))))
      if(!group.length)fail('Nothing here matches “'+match[1]+'”.')
      rule=staysRule(world,group,Number(match[2]))
    }else if((match=/^(?:press|push|trigger|activate|set off|trip|step on|enter) (.+)$/.exec(part))&&world.systems?.triggers?.length&&
        (pressed=triggerRule(world,match[1],actor,deadline!==undefined?{deadline}:{}))){
      rule=pressed
    }else if((match=/^(?:(?:finish|end|end up|stay|be left) )?(float|afloat|floating|sink|sunk|submerged|under ?water)(?: (?:in|on|to|at|under) .+)?$/.exec(part))||
       (match=/^(?:make |keep |get |leave )?(.+?) (?:to |should |must |end up |finish )?(floats?|floating|afloat|sinks?|sunk|submerged|under ?water)(?: (?:in|on|to|at|under) .+)?$/.exec(part))||
       (match=/^(sink|float) (.+)$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      const word=match[2]===undefined||/^(sink|float)$/.test(match[1])?match[1]:match[2]
      const who=match[2]===undefined?null:word===match[1]?match[2]:match[1]
      rule=waterRule(world,/^(?:float|afloat)/.test(word)?'floats':'sinks',who&&!/^(?:it|itself)$/.test(who)?resolve(who):actor,actor)
    }else if((match=/^(?:snap|break|tear|sever) (.+)$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      const every=/^(?:all|both) /.test(match[1]),ids=findLinks(world,match[1].replace(/^(?:all|both|any) (?:of )?/,''))
      if(!ids)fail('No rope, spring, chain or joint matches “'+match[1]+'”. Solid objects cannot shatter here, only joints and ropes can break.')
      rule=brokenRule(world,ids,actor,{...(every?{count:ids.length}:{}),...(deadline!==undefined?{deadline}:{})})
    }else if((match=/^(?:finish|end up|end|land|stop|come to rest|stay) inside (?:the )?(.+)$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      const cont=resolveContainer(match[1])
      if(!cont)fail('No container or opening matching “'+match[1]+'” found for “inside”.')
      rule={kind:'inside',name:cont.name,bounds:cont.bounds,...(cont.cavity?{target:cont.target,cavity:cont.cavity}:{}),stop:/^(?:stop|come to rest)/.test(part)}
    }else if((match=/^(?:jump|cross|leap|clear)(?: over| across)? (?:the )?gap$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      rule=inferGap()
    }else if((match=/^(?:hit|touch|strike|reach) (.+?) after (?:the )?(.+?) (opens?|swings? open|tilts?|tips?|falls?|moves?|shifts?)$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      const target=resolve(match[1]),subject=resolve(match[2])
      if(!items[subject].dynamic)fail(items[subject].name+' is fixed and cannot '+match[3]+'.')
      const evWord=match[3]
      const event=/^(?:open|swing)/.test(evWord)?'opens':/^(?:tilt|tip|fall)/.test(evWord)?'tilts':'moves'
      const threshold=event==='opens'?20:event==='tilts'?60:.15
      rule={kind:'afterEvent',subject,event,threshold,target}
    }else if((match=/^(?:knock|push|slide|drop|tip|shove|roll) (.+?) off (?:the |of (?:the )?)?(.+)$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      const support=resolve(match[2])
      const grpRe=/^(?:(at least|exactly|at most)\s+)?(all|both|\d+)\s+(?:the\s+)?(objects?|bod(?:y|ies)|dominos?|dominoes|blocks?|box(?:es)?|cubes?|targets?|pins?|cups?|mugs?|bumpers?|cones?|books?|bottles?|crates?|cans?)$/
      const gm=match[1].trim().match(grpRe)
      if(gm){
        const mod=gm[1]||'',qty=gm[2],rawType=gm[3]
        const type=rawType.endsWith('s')?rawType:(rawType==='box'?'boxes':rawType==='body'?'bodies':rawType==='domino'?'dominoes':rawType+'s')
        const t=rawType.toLowerCase()
        const subjects=items.flatMap((o,i)=>{
          if(!o.dynamic||i===support||i===actor)return []
          const nm=norm(o.name)
          const fits=/^domino/.test(t)?o.kind==='Domino'||/\bdomino\b/.test(nm):
            /^pin/.test(t)?/\bpin\b/.test(nm):/^cup/.test(t)?/\bcup\b/.test(nm):/^mug/.test(t)?/\bmug\b/.test(nm):
            /^cone/.test(t)?o.kind==='Cone'||/\bcone\b/.test(nm):/^book/.test(t)?/\bbook\b/.test(nm):
            /^bottle/.test(t)?/\bbottle\b/.test(nm):/^crate/.test(t)?/\bcrate\b/.test(nm):/^can/.test(t)?/\bcan\b/.test(nm):
            /^(?:box|block|cube)/.test(t)?o.kind==='Box':true
          return fits?[i]:[]
        })
        const mode=mod==='exactly'?'exact':mod==='at most'?'at_most':'at_least'
        const count=qty==='all'?subjects.length:qty==='both'?2:Number(qty)
        if(count<(mode==='at_least'?1:0)||count>subjects.length)fail('Found '+subjects.length+' movable '+type+' besides the launch object.')
        rule={kind:'offSupport',subjects,support,count,mode,type}
      }else{
        const subject=resolve(match[1])
        if(!items[subject].dynamic)fail(items[subject].name+' is fixed. Make it dynamic in the editor to knock it off.')
        if(subject===support)fail('Choose a support different from '+items[subject].name+'.')
        rule={kind:'offSupport',subject,support}
      }
    }else if((match=/^(?:knock|push|slide|drop|tip|shove) off (.+)$/.exec(part))||(match=/^(?:knock|push|slide|drop|tip|shove) (.+?) off$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      const subject=resolve(match[1])
      if(!items[subject].dynamic)fail(items[subject].name+' is fixed. Make it dynamic in the editor to knock it off.')
      const support=inferSupport(subject)
      if(support<0)fail('Could not find which support “'+items[subject].name+'” rests on. Name it explicitly, e.g. “Knock '+items[subject].name+' off Box”.')
      rule={kind:'offSupport',subject,support}
    }else if((match=/^(?:land|finish|end up|end|stop|come to rest) on (?:top of )?(.+)$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      const surfRaw=bare(match[1])
      if(surfRaw==='floor'||surfRaw==='ground'){
        rule={kind:'onSurface',subject:actor,surface:'floor',stop:/^(stop|come to rest)/.test(part)}
      }else{
        rule={kind:'on',target:resolve(match[1]),stop:/^(stop|come to rest)/.test(part)}
      }
    }else if((match=/^(?:knock|push|drop|slide|put|get|send|land|finish|end up|end) (.+?) (?:onto|on top of|on) (?:the )?(.+)$/.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      const surfRaw=bare(match[2])
      const surface=(surfRaw==='floor'||surfRaw==='ground')?'floor':resolve(match[2])
      const grpRe=/^(?:(at least|exactly|at most)\s+)?(all|both|\d+)\s+(?:the\s+)?(objects?|bod(?:y|ies)|dominos?|dominoes|blocks?|box(?:es)?|cubes?|targets?|pins?|cups?|mugs?|bumpers?|cones?|books?|bottles?|crates?|cans?)$/
      const gm=match[1].trim().match(grpRe)
      if(gm){
        const mod=gm[1]||'',qty=gm[2],rawType=gm[3]
        const type=rawType.endsWith('s')?rawType:(rawType==='box'?'boxes':rawType==='body'?'bodies':rawType==='domino'?'dominoes':rawType+'s')
        const t=rawType.toLowerCase()
        const subjects=items.flatMap((o,i)=>{
          if(!o.dynamic||i===surface||i===actor)return []
          const nm=norm(o.name)
          const fits=/^domino/.test(t)?o.kind==='Domino'||/\bdomino\b/.test(nm):
            /^pin/.test(t)?/\bpin\b/.test(nm):/^cup/.test(t)?/\bcup\b/.test(nm):/^mug/.test(t)?/\bmug\b/.test(nm):
            /^cone/.test(t)?o.kind==='Cone'||/\bcone\b/.test(nm):/^book/.test(t)?/\bbook\b/.test(nm):
            /^bottle/.test(t)?/\bbottle\b/.test(nm):/^crate/.test(t)?/\bcrate\b/.test(nm):/^can/.test(t)?/\bcan\b/.test(nm):
            /^(?:box|block|cube)/.test(t)?o.kind==='Box':true
          return fits?[i]:[]
        })
        const mode=mod==='exactly'?'exact':mod==='at most'?'at_most':'at_least'
        const count=qty==='all'?subjects.length:qty==='both'?2:Number(qty)
        if(count<(mode==='at_least'?1:0)||count>subjects.length)fail('Found '+subjects.length+' movable '+type+' besides the launch object.')
        rule={kind:'onSurface',subjects,surface,count,mode,stop:false,type}
      }else{
        const subject=resolve(match[1])
        if(!items[subject].dynamic)fail(items[subject].name+' is fixed. Make it dynamic to move it onto a surface.')
        if(subject===surface)fail('Choose a surface different from '+items[subject].name+'.')
        rule={kind:'onSurface',subject,surface,stop:false}
      }
    }else if((match=nearPattern.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      const target=resolve(match[3])
      rule={kind:'near',target,value:match[1]?meters(match[1],match[2]):1,...(items[target].kind==='Mesh'?{edge:true}:{})}
    }else if((match=distancePattern.exec(part))){
      if(clauseViaRaw)fail('Use “via” only with a hit, knock over, or move condition.')
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      rule={kind:/^(jump|rise|reach a height)/.test(part)||part.endsWith(' high')?'rise':'travel',value:meters(match[1],match[2])}
    }else if((match=/^(knock over|knock down|topple|tip over|move|push|displace|knock) (.+)$/.exec(part))){
      if(deadline!==undefined)fail('Use a positive time limit with a hit.')
      let name=match[2],kind=/^(move|push|displace)$/.test(match[1])?'move':'topple'
      if(match[1]==='knock'&&!/ (down|over)$/.test(name))fail('Try “knock over”, “knock off”, or “move”.')
      if(kind==='topple')name=name.replace(/ (down|over)$/,'')
      let value=kind==='topple'?60:.05
      const amount=kind==='move'&&movePattern.exec(name)
      if(amount){name=amount[1];value=meters(amount[2],amount[3])}
      const matchGroupItems=rawType=>{
        const t=rawType.toLowerCase()
        return items.flatMap((o,i)=>{
          const nm=norm(o.name)
          const fits=/^domino/.test(t)?o.kind==='Domino'||/\bdomino\b/.test(nm):
            /^target/.test(t)?/\btarget\b/.test(nm):
            /^pin/.test(t)?/\bpin\b/.test(nm):
            /^cup/.test(t)?/\bcup\b/.test(nm):
            /^mug/.test(t)?/\bmug\b/.test(nm):
            /^bumper/.test(t)?/\bbumper\b/.test(nm):
            /^cone/.test(t)?o.kind==='Cone'||/\bcone\b/.test(nm):
            /^book/.test(t)?/\bbook\b/.test(nm):
            /^bottle/.test(t)?/\bbottle\b/.test(nm):
            /^crate/.test(t)?/\bcrate\b/.test(nm):
            /^can/.test(t)?/\bcan\b/.test(nm):
            /^(?:box|block|cube)/.test(t)?o.kind==='Box':true
          return fits&&o.dynamic&&i!==actor?[i]:[]
        })
      }
      const GROUP_RE=/^(?:(at least|exactly|at most)\s+)?(all|both|\d+)\s+(?:the\s+)?(objects?|bod(?:y|ies)|dominos?|dominoes|blocks?|box(?:es)?|cubes?|targets?|pins?|cups?|mugs?|bumpers?|cones?|books?|bottles?|crates?|cans?)$/
      const group=name.match(GROUP_RE)
      const barePlural=!group&&name.match(/^(?:the\s+)?(objects|bodies|dominos|dominoes|blocks|boxes|cubes|targets|pins|cups|mugs|bumpers|cones|books|bottles|crates|cans)$/)
      if(barePlural){
        const type=barePlural[1]
        const targets=matchGroupItems(type)
        if(targets.length>=2){
          const sing=type.replace(/boxes$/,'box').replace(/bodies$/,'body').replace(/dominoes$/,'domino').replace(/s$/,'')
          fail('Ambiguous count in “'+part+'”: did you mean “all the '+type+'” or “at least 1 '+sing+'”? Specify “all”, “at least N”, “exactly N”, or “at most N”.')
        }
      }
      if(group){
        const mod=group[1]||''
        const qty=group[2]
        const rawType=group[3]
        const type=rawType.endsWith('s')?rawType:(rawType==='box'?'boxes':rawType==='body'?'bodies':rawType==='domino'?'dominoes':rawType+'s')
        const targets=matchGroupItems(rawType)
        const mode=mod==='exactly'?'exact':mod==='at most'?'at_most':'at_least'
        const count=qty==='all'?targets.length:qty==='both'?2:Number(qty)
        const minValid=mode==='at_least'?1:0
        if(count<minValid||count>targets.length)fail('Found '+targets.length+' movable '+type+' besides the launch object.')
        rule={kind,targets,count,mode,value,type}
      }else{
        const target=resolve(name)
        if(!items[target].dynamic)fail(items[target].name+' is fixed. Make it dynamic in the editor to move it.')
        rule={kind,targets:[target],count:1,mode:'at_least',value}
      }
      if(clauseViaRaw){
        if(hasRelay)fail('Use a single relay condition per goal.')
        const via=resolve(clauseViaRaw)
        if(via===actor||rule.targets.includes(via))fail('Choose a relay body separate from the launch object and target.')
        hasRelay=true
        pendingChain={kind:'chain',via,targets:rule.targets,type:rule.type||null}
      }
    }else{
      const avoid=avoidPattern.exec(part),hit=hitPattern.exec(part)
      if(avoid||hit||lastVerb){
        const kind=avoid?'avoid':hit?'hit':lastVerb
        if(deadline!==undefined&&(kind!=='hit'||deadline<=0))fail('Use a positive time limit with a hit.')
        const target=avoid?.[1]||hit?.[1]||part
        if(clauseViaRaw){
          if(kind!=='hit')fail('Use “via” only with a hit, knock over, or move condition.')
          if(ordered)fail('Cannot combine “then” with a relay (“via”) hit.')
          if(hasRelay)fail('Use a single relay condition per goal.')
          const via=resolve(clauseViaRaw),tgt=resolve(target)
          if(new Set([actor,via,tgt]).size!==3||!items[via].dynamic||items[tgt].dynamic)
            fail('Use a different movable relay and a fixed target.')
          hasRelay=true
          rule=deadline!==undefined?{kind:'hit',target:tgt,via,deadline}:{kind:'hit',target:tgt,via}
        }else{
          const group=target.match(/^(?:(?:(?:all|any|both) )(?:the )?(?:(doorway) )?(obstacles|walls|rails|targets|dominoes|dominos|bumpers|pins|blocks|boxes|balls|cups|mugs|cones|books|bottles|crates|cans)|(?:the )?(?:(doorway) )?(obstacles|walls|rails|targets|dominoes|dominos|bumpers|pins|blocks|boxes|balls|cups|mugs|cones|books|bottles|crates|cans)|(?:either )(?:the )?(?:(doorway) )?(wall|rail|obstacle|bumper))$/)
          if(group){
            const prefixWord=group[1]||group[3]||group[5]||''
            const rawType=group[2]||group[4]||group[6]
            const word=rawType.startsWith('domino')?'domino':rawType==='boxes'?'box':rawType.endsWith('s')?rawType.slice(0,-1):rawType
            const type=rawType.endsWith('s')?rawType:rawType+'s'
            const targets=items.flatMap((o,i)=>{
              if(i===actor)return []
              const toks=norm(o.name).split(' ')
              if(prefixWord&&!toks.includes(prefixWord))return []
              return (toks.includes(word)||o.kind.toLowerCase()===word)?[i]:[]
            })
            if(!targets.length)fail('No '+(prefixWord?prefixWord+' ':'')+type+' found by name or type.')
            if(ordered||deadline!==undefined)fail('Use a single object for this contact condition.')
            if(kind==='hit'&&target.startsWith('any ')){
              rule={kind:'hitAny',targets,type:(prefixWord?prefixWord+' ':'')+type}
            }else{
              rule={kind:kind==='hit'?'hitAll':'avoidAll',targets,type:(prefixWord?prefixWord+' ':'')+type}
            }
          }else rule=deadline!==undefined?{kind,target:resolve(target),deadline}:{kind,target:resolve(target)}
        }
      }else fail('Try “hit”, “avoid”, “knock over”, “knock off”, “move”, “jump the gap”, “finish near”, “travel” or “rise”.')
    }
    if(rule.value!==undefined&&(!(rule.value>0)||!Number.isFinite(rule.value)))fail('Use a positive distance.')
    if(rule.target===actor||rule.targets?.includes(actor))fail('Choose a different launch object or use “travel” for its own movement.')
    if(['hit','avoid','hitAll','avoidAll'].includes(rule.kind)){
      const ids=new Set(rule.targets||[rule.target])
      if(rules.some(r=>['hit','avoid','hitAll','avoidAll'].includes(r.kind)&&(r.targets||[r.target]).some(i=>ids.has(i))))
        fail('Give each contact target a single hit or avoid condition.')
    }
    if(ordered){
      if(previous<0||rule.kind!=='hit')fail('Use “then” only between two direct hits.')
      rule.after=previous
    }
    if(rule.kind==='hit'||rule.kind==='avoid'){
      lastVerb=rule.kind
    }else lastVerb=''
    previous=rule.kind==='hit'&&rule.via==null?rule.target:-1
    rules.push(rule)
    if(pendingChain)rules.push(pendingChain)
    if(clauseRoutes.length){
      const owner=['hit','near','on','topple','move'].includes(rule.kind)?rule:null
      for(const rr of clauseRoutes)pendingRoutes.push({rr,ownerRule:owner})
    }
  }
  // Bind each route rule to its exact clause owner (or reject ambiguous multi-hit binding)!
  const hitRules=rules.filter(r=>r.kind==='hit')
  const primaryEnd=rules.find(r=>r.kind==='near'||r.kind==='on')
  const primaryGroup=rules.find(r=>r.kind==='topple'||r.kind==='move')
  const actorX=items[actor].pos[0]
  const apMap=new Map(apertures.map(a=>[a.id,a]))
  for(const {rr,ownerRule} of pendingRoutes){
    let bound=ownerRule
    if(!bound){
      if(hitRules.length>1){
        fail('Ambiguous route “'+rr.label+'” across multiple hits. Place “through …” or “without going through …” directly on the hit it modifies.')
      }
      bound=hitRules[0]||primaryEnd||primaryGroup||null
    }
    if(bound?.kind==='hit'){
      rr.boundKind='hit'
      rr.boundTarget=bound.target
      rr.boundName=items[bound.target].name
      if(bound.after!=null){
        rr.afterTarget=bound.after
        rr.afterName=items[bound.after].name
        rr.expectedDir=Math.sign(items[bound.target].pos[0]-items[bound.after].pos[0])||Math.sign(items[bound.target].pos[0]-actorX)||1
      }else{
        rr.expectedDir=Math.sign(items[bound.target].pos[0]-actorX)||1
      }
    }else if(bound&&(bound.kind==='near'||bound.kind==='on')){
      rr.boundKind='finish'
      rr.boundTarget=bound.target
      rr.boundName=items[bound.target].name
      rr.expectedDir=Math.sign(items[bound.target].pos[0]-actorX)||1
    }else if(bound&&(bound.kind==='topple'||bound.kind==='move')){
      const meanX=bound.targets.reduce((s,i)=>s+items[i].pos[0],0)/bound.targets.length
      rr.boundKind='group'
      rr.boundTargets=bound.targets
      rr.expectedDir=Math.sign(meanX-actorX)||1
    }else{
      const lastAp=apMap.get(rr.apertures.at(-1))
      rr.boundKind='rollout'
      rr.expectedDir=lastAp?(Math.sign(lastAp.plane-actorX)||1):1
    }
    if(rr.apertures.length>1){
      rr.apertures=[...rr.apertures].sort((a,b)=>{
        const pa=apMap.get(a)?.plane??0,pb=apMap.get(b)?.plane??0
        return rr.expectedDir>=0?pa-pb:pb-pa
      })
    }
    if(rr.kind==='through')checkClearanceFor(rr.apertures)
    rules.push(rr)
  }
  return {actor,rules}
}

export function compileStructuredChecks(checks,world,actorIndex){
  if(!Array.isArray(checks)||!checks.length)fail('goal_checks must be a non-empty array of check objects.')
  const items=world.items
  const apertures=resolveLiveApertures(world)
  const resolveRef=ref=>{
    if(typeof ref==='number'&&Number.isInteger(ref)&&ref>=0&&ref<items.length)return ref
    const key=String(ref??'').trim()
    if(!key)fail('goal_checks part reference cannot be empty.')
    const byId=items.findIndex(o=>o.id===key)
    if(byId>=0)return byId
    const byName=items.findIndex(o=>o.name.toLowerCase()===key.toLowerCase())
    if(byName>=0)return byName
    const byPrefix=items.findIndex(o=>o.id.endsWith('.'+key))
    if(byPrefix>=0)return byPrefix
    fail('goal_checks references unknown part “'+key+'”.')
  }
  const resolveList=list=>{
    if(!Array.isArray(list)||!list.length)fail('goal_checks targets must be a non-empty array.')
    return list.map(resolveRef)
  }
  const rules=checks.map((c,ci)=>{
    if(!c||typeof c!=='object'||Array.isArray(c))fail(`goal_checks[${ci}] must be an object.`)
    const k=String(c.kind||'')
    if(k==='hit'||k==='avoid'){
      const target=resolveRef(c.target)
      if(target===actorIndex)fail(`goal_checks[${ci}]: target cannot be the launch actor.`)
      const out={kind:k,target}
      if(k==='hit'&&c.via!=null)out.via=resolveRef(c.via)
      if(k==='hit'&&c.after!=null)out.after=resolveRef(c.after)
      if(k==='hit'&&c.deadline!=null){
        if(!(Number.isFinite(c.deadline)&&c.deadline>0&&c.deadline<=10))fail(`goal_checks[${ci}].deadline must be in (0, 10].`)
        out.deadline=Number(c.deadline)
      }
      return out
    }
    if(k==='hitAll'||k==='hitAny'||k==='avoidAll'){
      const targets=resolveList(c.targets)
      if(targets.includes(actorIndex))fail(`goal_checks[${ci}]: targets cannot include the launch actor.`)
      return {kind:k,targets,type:String(c.type||'objects')}
    }
    if(k==='offSupport'){
      const support=resolveRef(c.support)
      if(Array.isArray(c.subjects)&&c.subjects.length){
        const subjects=resolveList(c.subjects)
        for(const s of subjects){
          if(!items[s].dynamic)fail(`goal_checks[${ci}]: subject “${items[s].name}” must be dynamic.`)
          if(s===support)fail(`goal_checks[${ci}]: subject and support must differ.`)
        }
        const mode=['at_least','exact','at_most'].includes(c.mode)?c.mode:'at_least'
        const count=c.count!=null?Number(c.count):subjects.length
        if(!Number.isInteger(count)||count<(mode==='at_least'?1:0)||count>subjects.length){
          fail(`goal_checks[${ci}].count (${count}) out of range for ${subjects.length} subjects.`)
        }
        return {kind:'offSupport',subjects,support,count,mode,type:String(c.type||'objects')}
      }
      const subject=resolveRef(c.subject)
      if(!items[subject].dynamic)fail(`goal_checks[${ci}]: subject “${items[subject].name}” must be dynamic.`)
      if(subject===support)fail(`goal_checks[${ci}]: subject and support must differ.`)
      return {kind:'offSupport',subject,support}
    }
    if(k==='onSurface'){
      const sRaw=String(c.surface??'floor').toLowerCase()
      const surface=(sRaw==='floor'||sRaw==='ground')?'floor':resolveRef(c.surface)
      if(Array.isArray(c.subjects)&&c.subjects.length){
        const subjects=resolveList(c.subjects)
        for(const s of subjects){
          if(!items[s].dynamic)fail(`goal_checks[${ci}]: subject “${items[s].name}” must be dynamic.`)
          if(s===surface)fail(`goal_checks[${ci}]: subject and surface must differ.`)
        }
        const mode=['at_least','exact','at_most'].includes(c.mode)?c.mode:'at_least'
        const count=c.count!=null?Number(c.count):subjects.length
        if(!Number.isInteger(count)||count<(mode==='at_least'?1:0)||count>subjects.length){
          fail(`goal_checks[${ci}].count (${count}) out of range for ${subjects.length} subjects.`)
        }
        return {kind:'onSurface',subjects,surface,count,mode,stop:Boolean(c.stop),type:String(c.type||'objects')}
      }
      const subject=resolveRef(c.subject)
      if(!items[subject].dynamic)fail(`goal_checks[${ci}]: subject “${items[subject].name}” must be dynamic.`)
      if(subject===surface)fail(`goal_checks[${ci}]: subject and surface must differ.`)
      return {kind:'onSurface',subject,surface,stop:Boolean(c.stop)}
    }
    if(k==='floats'||k==='sinks')return waterRule(world,k,c.subject!=null||c.target!=null?resolveRef(c.subject??c.target):actorIndex,actorIndex)
    if(k==='triggered'){
      if(c.deadline!=null&&!(c.deadline>0&&c.deadline<=10))fail(`goal_checks[${ci}].deadline must be in (0, 10].`)
      return triggerRule(world,c.trigger??c.target,actorIndex,c.deadline!=null?{deadline:Number(c.deadline)}:{})??fail(`goal_checks[${ci}]: no trigger “${c.trigger??c.target}”.`)
    }
    if(k==='stays')return staysRule(world,c.subjects?resolveList(c.subjects):[resolveRef(c.subject??c.target)],Number(c.seconds),{...(c.drop>0?{drop:Number(c.drop)}:{}),...(c.lean>0?{lean:Number(c.lean)}:{})})
    if(k==='broken'){
      const refs=c.targets??[c.target],ids=refs.flatMap(ref=>findLinks(world,String(ref??''))??
        fail(`goal_checks[${ci}]: no rope, spring or joint named “${ref}”.`))
      const count=c.count!=null?Number(c.count):c.mode==='all'?ids.length:1
      if(!Number.isInteger(count)||count<1||count>ids.length)fail(`goal_checks[${ci}].count (${count}) out of range for ${ids.length} joints.`)
      if(c.deadline!=null&&!(c.deadline>0&&c.deadline<=10))fail(`goal_checks[${ci}].deadline must be in (0, 10].`)
      return brokenRule(world,ids,actorIndex,{count,...(c.deadline!=null?{deadline:Number(c.deadline)}:{})})
    }
    if(k==='chain'){
      if(Array.isArray(c.sequence)&&c.sequence.length>=2){
        return {kind:'chain',sequence:resolveList(c.sequence),noSkip:c.noSkip!==false}
      }
      const via=resolveRef(c.via)
      const targets=resolveList(c.targets)
      return {kind:'chain',via,targets,type:c.type?String(c.type):null}
    }
    if(k==='topple'||k==='move'){
      const targets=c.targets?resolveList(c.targets):[resolveRef(c.target)]
      for(const t of targets)if(!items[t].dynamic)fail(`goal_checks[${ci}]: “${items[t].name}” must be dynamic.`)
      const mode=['at_least','exact','at_most'].includes(c.mode)?c.mode:'at_least'
      const count=c.count!=null?Number(c.count):targets.length
      if(!Number.isInteger(count)||count<(mode==='at_least'?1:0)||count>targets.length){
        fail(`goal_checks[${ci}].count (${count}) out of range for ${targets.length} targets.`)
      }
      const value=c.value!=null?Number(c.value):(k==='topple'?60:.05)
      if(!(Number.isFinite(value)&&value>0))fail(`goal_checks[${ci}].value must be positive.`)
      let causedBy=null
      if(c.causedBy==='sequence'||c.causedBy===true){
        causedBy=targets[0]===actorIndex?targets:[actorIndex,...targets]
      }else if(Array.isArray(c.causedBy)&&c.causedBy.length>=2){
        causedBy=resolveList(c.causedBy)
      }
      return {kind:k,targets,count,mode,value,...(c.type||targets.length>1?{type:String(c.type||'objects')}:{}),...(causedBy?{causedBy,noSkip:c.noSkip!==false}:{})}
    }
    if(k==='crossGap'){
      const gapMin=Number(c.gapMin??c.gapMinX),gapMax=Number(c.gapMax??c.gapMaxX)
      if(!Number.isFinite(gapMin)||!Number.isFinite(gapMax)||Math.abs(gapMax-gapMin)<.1){
        fail(`goal_checks[${ci}]: crossGap requires finite gapMin and gapMax separated by at least 0.1 m.`)
      }
      const axis=(c.axis==='z'||c.axis===2)?2:0
      const groundY=c.groundY!=null?Number(c.groundY):0
      const dir=c.dir===-1?-1:1
      return {kind:'crossGap',axis,gapMin:Math.min(gapMin,gapMax),gapMax:Math.max(gapMin,gapMax),groundY,dir,...(c.subject!=null?{subject:resolveRef(c.subject)}:{})}
    }
    if(k==='afterEvent'){
      const subject=resolveRef(c.subject),target=resolveRef(c.target)
      if(!items[subject].dynamic)fail(`goal_checks[${ci}]: afterEvent subject “${items[subject].name}” must be dynamic.`)
      const event=['opens','tilts','moves'].includes(c.event)?c.event:'opens'
      const threshold=c.threshold!=null?Number(c.threshold):(event==='opens'?20:event==='tilts'?60:.15)
      if(!(Number.isFinite(threshold)&&threshold>0))fail(`goal_checks[${ci}].threshold must be positive.`)
      return {kind:'afterEvent',subject,event,threshold,target}
    }
    if(k==='near'||k==='on'){
      const target=resolveRef(c.target)
      if(k==='near'&&!(Number.isFinite(Number(c.value??1))&&Number(c.value??1)>0))fail(`goal_checks[${ci}].value must be a positive distance in metres.`)
      return k==='near'?{kind:'near',target,value:Number(c.value??1),...(items[target]?.kind==='Mesh'?{edge:true}:{})}:{kind:'on',target,stop:Boolean(c.stop)}
    }
    if(k==='travel'||k==='rise'){
      const value=Number(c.value)
      if(!(Number.isFinite(value)&&value>0))fail(`goal_checks[${ci}].value must be positive.`)
      return {kind:k,value}
    }
    if(k==='inside'){
      if(c.opening){
        const ap=apertures.find(a=>a.id===c.opening||a.name.toLowerCase()===String(c.opening).toLowerCase())
        if(!ap)fail(`goal_checks[${ci}]: opening “${c.opening}” not found.`)
        return {kind:'inside',name:ap.name,bounds:{xMin:ap.xMin,xMax:ap.xMax,yMin:ap.yMin,yMax:ap.yMax,zMin:ap.zMin,zMax:ap.zMax},stop:Boolean(c.stop)}
      }
      if(!c.bounds||typeof c.bounds!=='object')fail(`goal_checks[${ci}]: inside requires opening or bounds.`)
      return {kind:'inside',name:String(c.name||'container'),bounds:c.bounds,stop:Boolean(c.stop)}
    }
    if(k==='through'||k==='avoidAperture'){
      const apIds=(c.apertures||[c.opening]).filter(Boolean).map(ref=>{
        const ap=apertures.find(a=>a.id===ref||a.name.toLowerCase()===String(ref).toLowerCase())
        if(!ap)fail(`goal_checks[${ci}]: opening “${ref}” not found.`)
        if(ap.valid===false)fail(ap.invalidReason)
        return ap.id
      })
      if(!apIds.length)fail(`goal_checks[${ci}]: specify at least one opening.`)
      const out={kind:k,apertures:apIds,label:String(c.label||apertures.find(a=>a.id===apIds[0]).name)}
      if(k==='avoidAperture')out.scope=c.scope==='beforeHit'?'beforeHit':'always'
      if(c.boundTarget!=null){
        const bt=resolveRef(c.boundTarget)
        out.boundKind='hit';out.boundTarget=bt;out.boundName=items[bt].name
      }else out.boundKind='rollout'
      const firstAp=apertures.find(a=>a.id===apIds[0])
      out.expectedDir=c.expectedDir??firstAp?.expectedDir??1
      return out
    }
    fail(`goal_checks[${ci}] has unsupported kind “${k}”.`)
  })
  return {goal:{actor:actorIndex,rules},lines:rules.map(r=>describe(r,items))}
}

export function describe(rule,items){
  const name=i=>clean(items[i].name)+' #'+(i+1)
  switch(rule.kind){
    case 'triggered':return 'Set off '+rule.label+(rule.deadline?' by '+rule.deadline+' s':'')
    case 'stays':return (rule.subjects.length===1?name(rule.subjects[0])+' stays':'All '+rule.subjects.length+' parts stay')+' up for '+rule.seconds+' s (drops ≤ '+Math.round(rule.drop*100)+' cm, tips ≤ '+rule.lean+'°)'
    case 'floats':return name(rule.subject)+' ends up floating in the water'
    case 'sinks':return name(rule.subject)+' ends up under water'
    case 'broken':return 'Break '+rule.label+(rule.count>1?' ('+rule.count+' of '+rule.links.length+')':'')+(rule.deadline?' by '+rule.deadline+' s':'')
    case 'hit':return rule.via!=null?'Hit '+name(rule.via)+', then it hits '+name(rule.target)+' (no direct hit)':
      (rule.after!=null?'Then hit ':'Hit ')+name(rule.target)+(rule.deadline?' by '+rule.deadline+' s':'')
    case 'avoid':return 'Avoid '+name(rule.target)
    case 'avoidAll':return 'Avoid all '+rule.targets.length+' '+rule.type
    case 'hitAll':return 'Hit all '+rule.targets.length+' '+rule.type
    case 'hitAny':return 'Hit at least 1 of '+rule.targets.length+' '+rule.type
    case 'offSupport':{
      if(Array.isArray(rule.subjects)&&rule.subjects.length){
        const mode=rule.mode||'at_least'
        const q=mode==='exact'?'Exactly '+rule.count+' of '+rule.subjects.length:mode==='at_most'?'At most '+rule.count+' of '+rule.subjects.length:'At least '+rule.count+' of '+rule.subjects.length
        return q+' '+(rule.type||'objects')+' leave '+name(rule.support)+' and end below its top'
      }
      return name(rule.subject)+' leaves '+name(rule.support)+' and ends below its top'
    }
    case 'onSurface':{
      const surfLabel=rule.surface==='floor'?'the floor':name(rule.surface)
      if(Array.isArray(rule.subjects)&&rule.subjects.length){
        const mode=rule.mode||'at_least'
        const q=mode==='exact'?'Exactly '+rule.count+' of '+rule.subjects.length:mode==='at_most'?'At most '+rule.count+' of '+rule.subjects.length:'At least '+rule.count+' of '+rule.subjects.length
        return q+' '+(rule.type||'objects')+' end on '+surfLabel+(rule.stop?' at ≤ 0.25 m/s':'')
      }
      return name(rule.subject)+' ends on '+surfLabel+(rule.stop?' at ≤ 0.25 m/s':'')
    }
    case 'crossGap':return 'Cross gap ('+(rule.axis===2?'Z ':'X ')+Number(rule.gapMin.toFixed(2))+' to '+Number(rule.gapMax.toFixed(2))+' m) without touching ground'
    case 'afterEvent':return 'Hit '+name(rule.target)+' after '+name(rule.subject)+' '+(rule.event==='opens'?'opens (≥ '+rule.threshold+'°)':rule.event==='tilts'?'tilts ≥ '+rule.threshold+'°':'moves ≥ '+rule.threshold+' m')
    case 'through':return 'Pass through '+rule.label+' ('+rule.apertures.length+(rule.apertures.length===1?' opening':' ordered openings')+(rule.boundKind==='hit'?' before hit':'')+')'
    case 'avoidAperture':return rule.scope==='always'
      ?'Never enter '+rule.label+' (entire rollout)'
      :'Bypass '+rule.label+(rule.boundKind==='hit'?' (on way to target)':' (do not pass through opening)')
    case 'chain':return Array.isArray(rule.sequence)&&rule.sequence.length>=2
      ?'Causal chain: '+rule.sequence.map(i=>name(i)).join(' → ')+(rule.noSkip!==false?' (no skipping)':'')
      :'Observed contact order via '+name(rule.via)+' → '+(rule.type||'target')+' (no direct hit)'
    case 'inside':return 'Finish inside '+rule.name+(rule.stop?' at ≤ 0.25 m/s':'')
    case 'on':return 'Finish supported by '+name(rule.target)+(rule.stop?' at ≤ 0.1 m/s':'')
    case 'near':return 'Finish ≤ '+rule.value+' m from '+name(rule.target)+(rule.edge?' (surface to surface)':' (centers)')
    case 'travel':return 'Finish ≥ '+rule.value+' m away horizontally'
    case 'rise':return 'Rise ≥ '+rule.value+' m above start'
    default:{
      const mode=rule.mode||'at_least'
      const quant=rule.type
        ?(mode==='exact'?'exactly '+rule.count+' of '+rule.targets.length+' '+rule.type:mode==='at_most'?'at most '+rule.count+' of '+rule.targets.length+' '+rule.type:'≥ '+rule.count+' '+rule.type)
        :name(rule.targets[0])
      const chainSuffix=Array.isArray(rule.causedBy)&&rule.causedBy.length>=2?' via chain '+name(rule.causedBy[0])+' → … → '+name(rule.causedBy[rule.causedBy.length-1]):''
      return (rule.kind==='topple'?'Tilt ':'Move ')+quant+' by ≥ '+rule.value+(rule.kind==='topple'?'°':' m')+' at finish'+chainSuffix
    }
  }
}
