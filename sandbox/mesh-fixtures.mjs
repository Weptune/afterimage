import { zipSync, strToU8 } from 'three/addons/libs/fflate.module.js'

export function meshFixtures(file){
  const files={}
  const points=Buffer.from(new Float32Array([0,0,0,1,0,0,0,1,0,0,0,1]).buffer)
  const indices=Buffer.from([0,2,1,0,1,3,1,2,3,0,3,2])
  const bin=Buffer.concat([points,indices])
  const doc={asset:{version:'2.0'},scene:0,scenes:[{nodes:[0,1]}],nodes:[{name:'A',mesh:0},{name:'B',mesh:0,translation:[3,0,0]}],
    buffers:[{byteLength:60,uri:'mesh.bin'}],bufferViews:[{buffer:0,byteLength:48},{buffer:0,byteOffset:48,byteLength:12}],
    accessors:[{bufferView:0,componentType:5126,count:4,type:'VEC3',min:[0,0,0],max:[1,1,1]},{bufferView:1,componentType:5121,count:12,type:'SCALAR'}],
    meshes:[{primitives:[{attributes:{POSITION:0},indices:1}]}]}
  files.gltf=[file('two.gltf',JSON.stringify(doc)),file('mesh.bin',bin)]
  delete doc.buffers[0].uri
  const json=JSON.stringify(doc)
  const chunk=Buffer.from(json.padEnd(Math.ceil(json.length/4)*4))
  const words=(...ints)=>Buffer.from(new Uint32Array(ints).buffer)
  const glb=Buffer.concat([words(0x46546c67,2,28+chunk.length+60,chunk.length,0x4e4f534a),chunk,words(60,0x004e4942),bin])
  files.glb=[file('two.glb',glb)]
  files.stl=[file('face.stl','solid face\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid face')]
  files.ply=[file('face.ply','ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n')]
  files.dae=[file('face.dae',`<COLLADA version="1.4.1" xmlns="http://www.collada.org/2005/11/COLLADASchema">
    <asset><unit meter="1"/><up_axis>Y_UP</up_axis></asset>
    <library_geometries><geometry id="g"><mesh>
      <source id="p"><float_array id="a" count="9">0 0 0 1 0 0 0 1 0</float_array>
      <technique_common><accessor source="#a" count="3" stride="3"/></technique_common></source>
      <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
      <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry></library_geometries>
    <library_visual_scenes><visual_scene id="scene"><node id="n"><instance_geometry url="#g"/></node></visual_scene></library_visual_scenes>
    <scene><instance_visual_scene url="#scene"/></scene></COLLADA>`)]
  const model=zipSync({
    '_rels/.rels':strToU8('<Relationships><Relationship Target="/3D/3dmodel.model" Id="r1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'),
    '3D/3dmodel.model':strToU8(`<model unit="meter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
      <resources><object id="1" type="model"><mesh><vertices><vertex x="0" y="0" z="0"/>
      <vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices>
      <triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh></object></resources>
      <build><item objectid="1"/></build></model>`)
  })
  files['3mf']=[file('face.3mf',model)]
  files.fbx=[file('face.fbx',`; FBX 7.4.0 project file
FBXHeaderExtension:  {
\tFBXVersion: 7400
}
Objects:  {
\tGeometry: 1, "Geometry::Triangle", "Mesh" {
\t\tVertices: *9 {
\t\t\ta: 0,0,0,1,0,0,0,1,0
\t\t}
\t\tPolygonVertexIndex: *3 {
\t\t\ta: 0,1,-3
\t\t}
\t}
\tModel: 2, "Model::Triangle", "Mesh" {
\t\tVersion: 232
\t}
}
Connections:  {
\tC: "OO",1,2
\tC: "OO",2,0
}`)]
  return files
}
