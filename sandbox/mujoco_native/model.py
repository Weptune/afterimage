"""Compile a selected MJCF package in memory. Never hand a user path to the compiler."""
import base64
from pathlib import PurePosixPath
import re
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


def require(value, message):
    if not value:
        raise ValueError(message)


def path(name):
    require(isinstance(name, str) and 0 < len(name) <= 1024, 'Invalid asset name.')
    name = name.replace('\\', '/')
    p = PurePosixPath(name)
    require(not p.is_absolute() and ':' not in name and '..' not in p.parts and
            '\x00' not in name and p.name, 'Only relative files inside the selected package are allowed.')
    return str(p)


def compile_files(root, files):
    """Resolve includes and convert all dependencies to unique flat VFS keys."""
    require(0 < len(files) <= 512, 'Select up to 512 model files.')
    resources = {}
    for f in files:
        key = path(f['name'])
        require(key not in resources, 'Duplicate asset name '+key)
        resources[key] = base64.b64decode(f['data'], validate=True)
    require(sum(map(len, resources.values())) <= 64*1024**2, 'Model package exceeds 64 MiB.')
    root = path(root)
    require(root in resources, 'Missing root XML.')
    used, xmls = set(), set()

    def resolve(name, base):
        name = path(name)
        options = [path(str(PurePosixPath(base).parent / name)), name]
        for k in options:
            if k in resources:
                return k
        # Loose browser selections lose directory names. Only accept unique basenames.
        same = [k for k in resources if PurePosixPath(k).name == PurePosixPath(name).name]
        require(len(same) == 1, 'Missing or ambiguous dependency '+name+'. Select the model folder.')
        return same[0]

    def parse(key, depth=0):
        require(depth < 24 and key not in xmls, 'Repeated or deeply nested XML include.')
        xmls.add(key)
        used.add(key)
        text = resources[key].decode('utf-8-sig')
        require(not re.search(r'<!\s*(DOCTYPE|ENTITY)', text, re.I), 'XML declarations with external resources are unsupported.')
        tree = ET.fromstring(text)
        for parent in list(tree.iter()):
            for child in list(parent):
                if child.tag == 'include':
                    part = parse(resolve(child.attrib['file'], key), depth+1)
                    i = list(parent).index(child)
                    parent[i:i+1] = list(part)
        return tree

    tree = parse(root)
    require(tree.tag == 'mujoco', 'Expected MJCF with a mujoco root.')
    dirs = {}
    for node in tree.iter('compiler'):
        for k in ('assetdir','meshdir','texturedir'):
            if k in node.attrib:
                dirs[k] = node.attrib.pop(k)
        node.attrib.pop('strippath', None)
    assets = {}
    for node in tree.iter():
        require(node.tag not in ('plugin','extension','include','attach','model','skin','flex','flexcomp'),
                'Unsupported native element '+node.tag+'. This viewer supports rigid assemblies.')
        for attr, value in list(node.attrib.items()):
            if attr not in ('file','fileback','filedown','filefront','fileleft','fileright','fileup'):
                continue
            require(node.tag in ('mesh','texture','hfield'), 'Unsupported file resource on '+node.tag)
            prefix = dirs.get('texturedir' if node.tag == 'texture' else 'meshdir', dirs.get('assetdir',''))
            ref = resolve(str(PurePosixPath(prefix) / path(value)), root)
            used.add(ref)
            if node.tag in ('mesh','texture','hfield') and attr=='file' and 'name' not in node.attrib:
                node.set('name', PurePosixPath(ref).stem)
            # Keep the source extension for MuJoCo's native content-type detection.
            suffix = PurePosixPath(ref).suffix
            require(re.fullmatch(r'\.[A-Za-z0-9]+', suffix), 'Expected an asset file extension.')
            alias = 'asset_'+str(len(assets))+suffix
            node.set(attr, alias)
            assets[alias] = resources[ref]
    xml = ET.tostring(tree, encoding='unicode')
    model = mj.MjModel.from_xml_string(xml, assets=assets)
    require(model.nbody<=1024 and model.ngeom<=5000 and model.nu<=512 and model.nv<=3000 and
            model.nmeshvert<=500000 and model.nmeshface<=1000000 and model.nhfielddata<=300000,
            'Model exceeds the local viewer budget.')
    require(model.ngeom>0, 'The MJCF contains no geometry to display.')
    return model, tree.get('model') or PurePosixPath(root).stem, sorted(used)


def motor_joint(m, i):
    j = int(m.actuator_trnid[i,0])
    if (m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT and
            int(m.jnt_type[j]) in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE) and
            m.actuator_dyntype[i] == mj.mjtDyn.mjDYN_NONE and
            m.actuator_gaintype[i] == mj.mjtGain.mjGAIN_FIXED and
            m.actuator_biastype[i] == mj.mjtBias.mjBIAS_NONE and
            m.actuator_gear[i,0]*m.actuator_gainprm[i,0] != 0):
        return j
    return None


def driven_bodies(m):
    # Include descendants such as a fingertip without its own actuator.
    roots = set()
    for i, (kind, (a, _)) in enumerate(zip(m.actuator_trntype, m.actuator_trnid)):
        if int(kind) in (mj.mjtTrn.mjTRN_JOINT, mj.mjtTrn.mjTRN_JOINTINPARENT):
            roots.add(int(m.jnt_bodyid[a]))
        elif kind == mj.mjtTrn.mjTRN_SITE:
            roots.add(int(m.site_bodyid[a]))
        elif kind == mj.mjtTrn.mjTRN_BODY:
            roots.add(int(a))
    roots.discard(0)
    for i in range(1, m.nbody):
        if m.body_parentid[i] in roots:
            roots.add(i)
    return sorted(roots)


def describe(m):
    geoms, meshes, heights = [], [], []
    for i in range(m.ngeom):
        g = m.geom(i)
        kind = mj.mjtGeom(int(m.geom_type[i])).name[7:].lower()
        material = int(m.geom_matid[i])
        rgba = m.mat_rgba[material] if material>=0 and np.allclose(g.rgba,[.5,.5,.5,1]) else g.rgba
        geoms.append(dict(name=g.name,kind=kind, body=int(m.geom_bodyid[i]), size=g.size.tolist(),
                          position=g.pos.tolist(), quat=g.quat.tolist(), group=int(m.geom_group[i]),
                          data=int(m.geom_dataid[i]), rgba=rgba.tolist()))
    for i in range(m.nmesh):
        v,f = m.mesh_vertadr[i],m.mesh_faceadr[i]
        meshes.append(dict(vertices=m.mesh_vert[v:v+m.mesh_vertnum[i]].flatten().tolist(),
                           indices=m.mesh_face[f:f+m.mesh_facenum[i]].flatten().tolist()))
    for i in range(m.nhfield):
        start = m.hfield_adr[i]
        nr,nc = int(m.hfield_nrow[i]), int(m.hfield_ncol[i])
        heights.append(dict(rows=nr,cols=nc,size=m.hfield_size[i].tolist(),
                            data=m.hfield_data[start:start+nr*nc].tolist()))
    bodies = [dict(name=m.body(i).name or 'Body '+str(i),parent=int(m.body_parentid[i]),
                   mass=float(m.body_mass[i])) for i in range(m.nbody)]
    joints = [dict(name=m.joint(i).name or 'Joint '+str(i),body=int(m.jnt_bodyid[i]),
                   kind=mj.mjtJoint(int(m.jnt_type[i])).name[6:].lower(),
                   q=int(m.jnt_qposadr[i]),v=int(m.jnt_dofadr[i]),
                   limits=m.jnt_range[i].tolist() if m.jnt_limited[i] else None) for i in range(m.njnt)]
    actuators = [dict(name=m.actuator(i).name or 'Actuator '+str(i),motor=motor_joint(m,i),
                      limits=m.actuator_ctrlrange[i].tolist() if m.actuator_ctrllimited[i] else None)
                 for i in range(m.nu)]
    sensors = [dict(name=m.sensor(i).name or 'Sensor '+str(i),start=int(m.sensor_adr[i]),size=int(m.sensor_dim[i]))
               for i in range(m.nsensor)]
    sites=[dict(name=m.site(i).name,body=int(m.site_bodyid[i])) for i in range(m.nsite)]
    return dict(version=mj.__version__,dt=m.opt.timestep,gravity=m.opt.gravity.tolist(),geoms=geoms,
                sites=sites,driven=driven_bodies(m),
                meshes=meshes,heights=heights,bodies=bodies,joints=joints,actuators=actuators,sensors=sensors,
                tendons=m.ntendon,keys=[m.key(i).name or 'Key '+str(i) for i in range(m.nkey)])
