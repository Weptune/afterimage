# Afterimage world interchange v1

[Try the example locally](http://127.0.0.1:4176/#parcel) · [Example package](examples/Parcel.aiworld) · [Registry](src/importers.js) · [World conversion](src/interchange.js) · [Evidence validation](src/context.js)

## Try it

Run `npm start` in the sandbox or open the built HTML offline. Drop [Parcel.aiworld](examples/Parcel.aiworld) onto the viewport. **World → World data** shows what was imported and which records are passive. **Export .aiworld** saves the starting scene with its assets and evidence. Ordinary **Save world** keeps editor state in .afterimage. Versions 1 and 2 still load. New saves with context use version 3 so older readers cannot silently discard it.

In **V2 Compare**, click **Open bundled demo**. The editor replays the most recent compatible sandbox recording and checks every position before offering a forecast. Record a different push and click **Export world + demo** to keep both recordings. Play always simulates the current starting scene. Passive tracks never drive bodies. Comparison requires the existing local inference service for predictions. Import, replay and export also work offline.

Parcel is a synthetic example containing two playable bodies, a camera, a reference frame, a joint sensor, two tracked positions and an encoder track. The camera, Unity and ROS labels demonstrate source mappings with no actual external project or recording involved. [The generator](examples/make-interchange.mjs) uses local Rapier simulation for the demo.

## Interface

A reader receives local files and returns a plain JSON world plus a separate map of decoded assets. The editor, renderer, simulation handles and inference service stay outside the interchange document. All built-in readers go through the same registry. Add a trusted module at build time using the same interface.

```js
import {importers} from './src/importers.js'
import {describe} from './src/interchange.js'
import {make} from './src/world.js'
import {coordinates,frames} from './src/coordinates.js'

// Minimal example for a custom JSON export containing one point in centimetres.
importers.register({
  id:'point-export', extensions:['pointscene'],
  async read(root, companions, options){
    const data=JSON.parse(await root.text())
    const pos=coordinates(frames.unreal).position(data.position)
    const item=make('Ball',pos,{id:data.id,size:[.2,.2,.2]})
    return {world:describe({name:'Point scene',items:[item],gravity:9.81,floor:true})}
  }
})
const packet=await importers.open([new File(['{"id":"ball","position":[0,0,100]}'],'one.pointscene')])
// packet.scene.items[0].pos is [0,1,0]
```

- `registry()` creates an isolated registry. Each lowercase extension has one owner. Dispatch variants of a shared container inside its reader. A file cannot register executable code.
- `importers.read(files,{root})` decodes inputs and reports sources, counts, warnings and required external capabilities. A backend can inspect this result before deciding to use it. This step alone does not certify playability.
- `importers.open(files,options)` also projects to the local runtime and validates the result. The UI replaces the current scene only after a successful open. The registry rejects ambiguous roots unless one is selected. Mesh placement accepts `mode`, `unit`, `split`, `origin` and an optional destination `base:{scene,assets}`.
- `describe(scene)` creates an independent JSON world. `project(world,assets)` creates an independent editor scene. `serializeWorld(scene,assets)` embeds the referenced files once per source and returns JSON text.
- Mesh readers support GLB, glTF, OBJ, STL, PLY, FBX, DAE and 3MF. The offline MJCF converter handles simple primitives. The served editor dispatches MJCF to [native MuJoCo](MUJOCO.md) using the same registry. Its package requires `mujoco.native` and cannot be projected onto Rapier.

## File contract

An .aiworld is UTF-8 JSON with two keys, `world` and `assets`. The minimal empty scene is

```json
{
  "world": {
    "format": "afterimage-world",
    "version": 1,
    "space": "right-handed-y-up-m-kg-s-xyzw",
    "name": "Empty",
    "gravity": [0,-9.81,0],
    "floor": false,
    "entities": []
  },
  "assets": {"sources": [], "refs": []}
}
```

| Part | Contract |
|---|---|
| World | World-space positions in metres, Y up, gravity vector in m/s². Unit quaternions in XYZW order. A positive sandbox gravity setting pulls down. |
| Entity | Stable string id, display name, position, orientation, shape, body, appearance and optional link. Entities are ordered for replay. Cross-references use IDs. |
| Shape | Kind Box, Ball, Domino, Cylinder, Cone, Ramp or Mesh. Full XYZ size in metres. Mesh has an asset ID and optional box override. Fixed meshes use triangles and moving meshes use convex hulls. |
| Body | Dynamic flag, mass in kg, friction and restitution in [0,1], velocity in m/s, optional angularVelocity in rad/s. Use explicit estimates for missing properties and document assumptions in the link. |
| Appearance | Hex color, or null for an original mesh material. Optional detail string. |
| Systems | Optional [joints, acceleration fields and follower controllers](WORLD-SYSTEMS.md) with stable body references. Joint anchor offsets are local to bodies. |
| Assets | Sources contain a split flag and local files with name, type and base64 data. Refs map id to zero-based source and part index i. Runtime asset keys may be remapped on load to isolate undo history. Never use them as entity IDs. |
| Context | Optional lists sources, nodes, tracks, actions, warnings and requires, plus optional extensions. Use emptyContext() when starting a new reader. |
| Source | Unique id, kind, name, optional source frame and extensions. Source frames document the conversion already performed. |
| Link | Optional source ID, original key, parent ID, confidence in [0,1] and extensions. Parent links preserve hierarchy for identification. Child transforms are already in world space. No joint or transform inheritance is implied. |
| Node | Passive named entity with id, role, world position and orientation. Cameras, semantic groups, sensors and frames share the body ID namespace. Optional link and extensions. |
| Track | Unique id, entity ID, optional source, channel, unit and samples. Each sample has strictly increasing nonnegative time in seconds, a finite fixed-width value array and optional confidence. Position uses m, orientation uses xyzw. Other channels are data only. |
| Action | Unique id, target entity ID, optional source, channel, unit, time in seconds and numeric value array. Impulse uses N*s. Tracks and actions share an ID namespace. Use the source to group recordings, with time relative to the recording start. |
| Requirements | Any nonempty requires list blocks local playback. Use it when behavior depends on a native engine, script, actuator or missing solver. Add warnings for approximations users can review. Extensions carry inert JSON, never executable code. |

The [coordinate converter](src/coordinates.js) supplies signed axis and length mappings for common Unity, Unreal, ROS, optical-camera and MuJoCo conventions. An axes array describes where each positive source axis points. Check the actual exporter convention before applying one. Normalize scale, offsets, nested transforms, velocities and time in the reader. Convert quaternions and angular vectors with reflection parity. Reverse triangle winding after reflections. Dimension permutation for axis-aligned sizes does not replace a mesh transform. Camera intrinsics and timestamps alone do not establish metric scale.

## Limits and future adapters

- Video reconstruction must supply a calibrated pose, scale, tracked objects, colliders and uncertainty. Store camera intrinsics and per-property assumptions in extensions. The importer has no pixel-to-geometry model.
- Game exporters can supply scene IDs, collider shapes, transforms and velocities. Mark native-only behavior in requires. No Unity or Unreal project parser, native bridge, script execution or determinism guarantee is included.
- Native MuJoCo stores original files, control logs and engine metadata under `context.extensions["mujoco.native"]`. Body nodes describe the initial hierarchy. Native execution uses the model files. ROS transport and other robotics backends are separate work.
- Version 1 is a bounded snapshot and short recording format. The editor currently accepts vertical gravity, up to 1,500 bodies, 5,000 passive nodes, 5,000 tracks, 250,000 samples and 100,000 actions. Mesh imports have a 128 MiB per-source limit. V2 retains its independent 160-node limit. Long video, large logs and engine binaries should remain outside this file.
- Duplicates get new IDs and no source link. Removing a body removes actions and tracks targeting it and clears parent links to it. Undo restores them. Other edits keep observations as historical evidence. The sandbox checks replay before using a bundled clip. Only the known sandbox clip format feeds V2. Unknown telemetry is never fed to the model.

From the sandbox folder run `npm run build` and `npm run test:world` for the interchange suite. Run `npm test` for all offline regressions. These tests require no training.
