import * as T from 'three'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'

// Printed markings, softbox reflections and floor occlusion are render-only.
// The same object transforms drive the Rapier simulation and the artwork.
function add(parent,geometry,material,x=0,y=0,z=0){
  const node=new T.Mesh(geometry,material)
  node.position.set(x,y,z)
  parent.add(node)
  return node
}
function print(width,height,draw){
  const canvas=document.createElement('canvas')
  canvas.width=width
  canvas.height=height
  draw(canvas.getContext('2d'),width,height)
  const map=new T.CanvasTexture(canvas)
  map.colorSpace=T.SRGBColorSpace
  map.anisotropy=4
  return map
}
const ink=color=>new T.MeshBasicMaterial({color})
function ground(parent,map,w,d,x=0,z=0){
  const m=new T.MeshBasicMaterial({map,transparent:true,depthWrite:false})
  const paper=add(parent,new T.PlaneGeometry(w,d),m,x,.001,z)
  paper.rotation.x=-Math.PI/2
  paper.renderOrder=-3
  return paper
}
function bench(app,world){
  const map=print(2048,1024,(c,w,h)=>{
    c.translate(w/2,h/2)
    c.scale(128,128)
    c.strokeStyle='#716f6459'
    c.lineWidth=.012
    c.beginPath()
    for(let j=-3;j<=3;j++)for(let i=-7;i<=7;i++){
      c.moveTo(i-.045,j);c.lineTo(i+.045,j)
      c.moveTo(i,j-.045);c.lineTo(i,j+.045)
    }
    c.stroke()
    const [x,,z]=world.items[0].pos
    c.beginPath()
    c.strokeStyle='#514f4594'
    for(let i=0;i<4;i++){
      c.moveTo(x+.7*Math.cos(i*Math.PI/2+.09),z+.7*Math.sin(i*Math.PI/2+.09))
      c.arc(x,z,.7,i*Math.PI/2+.09,(i+1)*Math.PI/2-.09)
    }
    c.stroke()
    c.fillStyle='#615e56af'
    c.textAlign='center'
    c.font='.138px Consolas, monospace'
    for(let i=-50;i<=50;i++){
      c.fillRect(i*.1,2.3,.012,i%10===0?.155:i%5===0?.095:.053)
      if(i%10===0)c.fillText(String(i/10),i*.1,2.68)
    }
  })
  ground(app.scene,map,16,8)
}
function table(app){
  const felt=print(1536,768,(c,w,h)=>{
    const grad=c.createRadialGradient(620,310,30,700,380,820)
    grad.addColorStop(0,'#327f71')
    grad.addColorStop(1,'#115246')
    c.fillStyle=grad;c.fillRect(0,0,w,h)
    const data=c.getImageData(0,0,w,h)
    let n=392
    for(let i=0;i<data.data.length;i+=4){
      n=Math.imul(n,1664525)+1013904223|0
      const noise=n/2147483648*9
      for(let k=0;k<3;k++)data.data[i+k]+=noise
    }
    c.putImageData(data,0,0)
    c.strokeStyle='#fffde080';c.lineWidth=2;c.beginPath()
    c.moveTo(349,0);c.lineTo(349,h)
    c.moveTo(349,205);c.arc(349,384,179,-Math.PI/2,Math.PI/2,true);c.stroke()
  })
  ground(app.scene,felt,10.25,4.75)
  const wood=new T.MeshStandardMaterial({color:0x48291c,roughness:.34})
  const dot=ink(0xf4e4bd)
  for(const side of [-1,1]){
    for(const along of [false,true]){
      const r=add(app.scene,new RoundedBoxGeometry(along?11.29:5.29,.52,.25,3,.045),wood,
        along?0:5.51*side,.257,along?2.75*side:0)
      if(!along)r.rotation.y=Math.PI/2
      for(let j=along?-4:-2;j<=(along?4:2);j++){
        const mark=add(r,new T.BoxGeometry(.052,.008,.052),dot,j*1.2,.26)
        mark.rotation.y=Math.PI/4
      }
    }
  }
}
// Two rectangular studio lights reflected in the polished spheres.
function lacquer(mat){
  mat.roughness=.24
  mat.onBeforeCompile=shader=>{
    shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
      vec3 r = inverseTransformDirection(reflect(-normalize(vViewPosition),normal),viewMatrix);
      float edge = pow(1.-max(dot(normal, normalize(vViewPosition)),0.),3.);
      vec2 a = abs(r.xy-vec2(-.47,.62));
      float box = (1.-smoothstep(.23,.34,a.x))*(1.-smoothstep(.085,.16,a.y))*step(.0,r.z);
      float strip = smoothstep(.81,.98,dot(r,normalize(vec3(1.,.3,-.2))));
      outgoingLight+=vec3(.95,.98,1.)*(edge*.28+.73*box+.31*strip);
      #include <opaque_fragment>`)
  }
}

// A soft footprint follows each body, including when it tips over.
function footprint(app,node,item){
  const size=new T.Vector3(...item.size).multiplyScalar(.5)
  const extent=size.length()+.82
  const half={value:new T.Vector2()},strength={value:0}
  const m=new T.ShaderMaterial({
    uniforms:{halfSize:half,strength},transparent:true,depthWrite:false,
    vertexShader:`varying vec2 p;void main(){
      p=position.xy;
      gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
    }`,
    fragmentShader:`varying vec2 p;uniform vec2 halfSize;uniform float strength;
      void main(){
        vec2 q=max(abs(p)-halfSize,vec2(0.));
        float d=length(q);
        float shade=.41*exp(-d*13.)+.22*exp(-d*3.9);
        gl_FragColor=vec4(.075,.047,.025,strength*shade);
      }`
  })
  const patch=add(app.scene,new T.PlaneGeometry(2*extent,2*extent),m)
  patch.rotation.x=-Math.PI/2
  patch.renderOrder=-2
  const mat=new T.Matrix4()
  return ()=>{
    const e=mat.makeRotationFromQuaternion(node.quaternion).elements
    const span=i=>Math.abs(e[i])*size.x+Math.abs(e[i+4])*size.y+Math.abs(e[i+8])*size.z
    const ball=item.kind==='Ball'
    if(ball)half.value.set(.035,.035)
    else half.value.set(.87*span(0),.87*span(2))
    strength.value=Math.exp(-Math.max(0,node.position.y-(ball?size.y:span(1)))*3)
    patch.visible=strength.value>.005
    patch.position.set(node.position.x,.003,node.position.z)
  }
}

function detailing(node,item,index){
  const [x,y,z]=item.size
  const face=node.children[0]
  if(item.kind==='Ball'){
    lacquer(face.material)
    return
  }
  if(item.kind==='Domino'){
    face.geometry.dispose()
    face.geometry=new RoundedBoxGeometry(x,y,z,3,.038)
    const pigment=ink(index<10?0xfff1cf:0x392a1f)
    for(const sign of [-1,1]){
      const side=sign*(x/2+.001)
      add(node,new T.BoxGeometry(.003,.012,z*.79),pigment,side)
      for(const k of [-1,1]){
        const count=(index+(k===1?2:0))%6+1
        const spots=[]
        if(count%2)spots.push([0,0])
        if(count>=2)spots.push([1,1],[-1,-1])
        if(count>=4)spots.push([-1,1],[1,-1])
        if(count===6)spots.push([0,1],[0,-1])
        for(const [v,u] of spots){
          add(node,new T.CircleGeometry(.054,16),pigment,side,k*.36+v*.18,u*.21).rotation.y=sign*Math.PI/2
        }
      }
    }
  }else if(item.name==='Wall'){
    const rib=new T.MeshStandardMaterial({color:0x434548})
    for(let j=-12;j<=12;j++)for(const side of [-1,1])
      add(node,new T.BoxGeometry(.023,y-.18,.067),rib,side*x/2,0,j*.142)
    for(const side of [-1,1]){
      for(const k of [-1,1])add(node,new T.CircleGeometry(.042,20),ink(0x161819),0,k*.69,side*(z/2+.002)).rotation.y=side>0?0:Math.PI
    }
  }else if(item.name==='Gold block'){
    for(const side of [-1,1]){
      add(node,new T.RingGeometry(.122,.167,48),ink(0x483012),0,0,side*(z/2+.001)).rotation.y=side>0?0:Math.PI
    }
  }
}

export function studio(app,world,study){
  app.scene.background.set(0xebeae5)
  app.scene.fog.color.copy(app.scene.background)
  app.renderer.shadowMap.type=T.VSMShadowMap
  app.key.intensity=2.22
  app.key.shadow.mapSize.set(1024,1024)
  app.key.shadow.radius=6
  app.key.shadow.blurSamples=8
  app.key.shadow.bias=-.0006
  app.floor.material.color.set(0x3b332a)
  app.floor.material.opacity=.28
  app.floor.renderOrder=-1
  app.grid.visible=false
  app.scene.children.find(o=>o.isHemisphereLight).intensity=1.25
  app.update(world,null,'select',false)
  const shadows=world.items.map((item,i)=>{
    const node=app.views.get(item.id)
    detailing(node,item,i)
    return footprint(app,node,item)
  })
  if(study.id==='bank')table(app)
  else bench(app,world)
  const direction=new T.Vector3(...study.direction).normalize()
  const home=()=>{
    app.fit(null,direction)
    const target=app.controls.target
    target.set(0,study.height,0)
    const distance=Math.max(study.distance,22/app.camera.aspect)
    app.camera.position.copy(target).addScaledVector(direction,distance)
    app.key.position.set(-7,13,5)
    app.controls.update()
    app.dirty=true
  }
  home()
  window.addEventListener('resize',()=>{app.resize();home()})
  return {home,update:()=>{for(const draw of shadows)draw()}}
}
