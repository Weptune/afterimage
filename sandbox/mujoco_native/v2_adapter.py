"""Frozen simulation-to-simulation adapter. Only the private screening copy is modified."""
import math
from pathlib import Path
import sys
from time import perf_counter

from model import mj, np, require

# Native coordinates (x,y,z) -> the editor's right-handed Y-up (x,z,-y).
R=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
FEATURE_MASS_FLOOR=1e-6
_net=None


def moving_bodies(m):
    return np.flatnonzero((m.body_weldid!=0)&(m.body_mass>0))


def motion(m,d,ids):
    velocities=np.empty((len(ids),6))
    for row,b in enumerate(ids):
        mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,int(b),velocities[row],0)
    return velocities[:,3:]@R,velocities[:,:3]@R


def encode(m,d,ids):
    """One node per link, dominant shape, plus samples of the static geometry."""
    dynamic=set(ids)
    nodes=[]
    surface=[]
    edges=[]
    gravity=-m.opt.gravity[2]
    for b in range(1,m.nbody):
        geoms=np.flatnonzero(m.geom_bodyid==b)
        shape=1
        size=np.full(3,.01)
        friction=.5
        if len(geoms):
            g=geoms[m.geom_rbound[geoms].argmax()]
            shape={mj.mjtGeom.mjGEOM_SPHERE:0,mj.mjtGeom.mjGEOM_CAPSULE:2,
                   mj.mjtGeom.mjGEOM_CYLINDER:2,mj.mjtGeom.mjGEOM_MESH:3}.get(m.geom_type[g],1)
            size=2*(m.geom_aabb[g,3:]@np.abs(R)).clip(.001,100)
            friction=float(m.geom_friction[g,0])
        # XYZ Euler features in the editor convention, from the link orientation.
        a=R.T@d.xmat[b].reshape(3,3)@R
        angles=[math.atan2(-a[1,2],a[2,2]),math.asin(np.clip(a[0,2],-1,1)),math.atan2(-a[0,1],a[0,0])]
        nodes.append([*np.eye(5)[shape],float(b in dynamic),*(d.xipos[b]@R),*size,
                      *np.sin(angles),*np.cos(angles),*np.zeros(6),
                      math.log(max(FEATURE_MASS_FLOOR,m.body_mass[b])),friction,0.,gravity/10])
        parent=m.body_parentid[b]
        if not parent or m.body_jntnum[b]!=1:
            continue
        j=m.body_jntadr[b]
        k=m.jnt_type[j]
        if int(k) not in (mj.mjtJoint.mjJNT_HINGE,mj.mjtJoint.mjJNT_BALL):
            continue
        for x,y in [(b,parent),(parent,b)]:
            def local(i):
                return (d.xanchor[j]-d.xipos[i])@d.xmat[i].reshape(3,3)@R
            axis=d.xaxis[j]@d.xmat[x].reshape(3,3)@R
            edges.append([x-1,y-1,[float(k==mj.mjtJoint.mjJNT_HINGE),float(k==mj.mjtJoint.mjJNT_BALL),
                                    *local(x),*local(y),*axis,*np.zeros(5)]])
    velocity,spin=motion(m,d,ids)
    for i,b in enumerate(ids):
        nodes[b-1][18:24]=[*velocity[i],*spin[i]]
    # The full mesh remains in the solver. Bound tokenization independently of triangle count.
    static=np.flatnonzero(m.body_weldid[m.geom_bodyid]==0)
    for g in static:
        center,normal,extent=m.geom_aabb[g,:3],np.eye(3),m.geom_aabb[g,3:].clip(.001,6)
        rot=d.geom_xmat[g].reshape(3,3).T
        points=center+normal*extent
        areas=4*np.prod(extent)/extent
        if m.geom_type[g]==mj.mjtGeom.mjGEOM_PLANE:
            points=np.array([[x,y,0.] for x in range(-3,4) for y in range(-3,4)])
            normal=np.tile([0.,0.,1.],(len(points),1))
            areas=np.ones(len(points))
        elif m.geom_type[g]==mj.mjtGeom.mjGEOM_MESH:
            mesh=m.geom_dataid[g]
            idx=m.mesh_faceadr[mesh]+np.linspace(0,m.mesh_facenum[mesh]-1,min(128,m.mesh_facenum[mesh]),dtype=int)
            tri=m.mesh_vert[m.mesh_vertadr[mesh]+m.mesh_face[idx]]
            points=tri.mean(1)
            normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            areas=np.linalg.norm(normal,axis=1)/2
            normal=normal/np.maximum(2*areas[:,None],1e-10)
        for p,n,w in zip((points@rot+d.geom_xpos[g])@R,normal@rot@R,areas):
            surface.append([*p,*n,w,m.geom_friction[g,0],0.])
    if len(surface)>512:
        surface=[surface[i] for i in np.linspace(0,len(surface)-1,512,dtype=int)]
    return dict(nodes=nodes,edges=edges,surface=surface or [[0.]*9],gravity=gravity)


def calibrate(m,d,ids,observed,nominal,seconds,*,use_field):
    """Condition once on the held control, never on the test action or its outcome."""
    global _net
    start=perf_counter()
    root=str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0,root)
    import torch
    from afterimage_wm.gen2_live.service import load, graph, REPORT
    from afterimage_wm.gen2.model import field
    if _net is None:
        require(torch.cuda.is_available(),'V2 requires CUDA. Choose native physics on this machine.')
        torch.set_num_threads(2)
        _net=load()  # checks the original study digest, eval mode, gradients disabled
    loaded=perf_counter()
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        scene=graph(encode(m,d,ids))
        def track(x):
            return torch.as_tensor(np.asarray(x)@R,dtype=torch.float32,device='cuda')
        ref=track(nominal)
        fps=len(ref)/seconds
        # Motor controls enter via their nominal trajectory, not a center impulse.
        program=_net.condition(scene,_net.prepare(scene),track(observed),ref,
                               torch.zeros_like(ref),fps=fps,prior=False)
        if use_field:
            velocity=torch.diff(ref,dim=0,prepend=scene.start[None])*fps
            acc,torque=field(program,scene.start,ref,velocity,scene.spin.expand_as(ref))
        gravity=program.gravity.item()
        props=program.properties.cpu().numpy()
        require(np.isfinite(props).all() and math.isfinite(gravity),'Nonfinite V2 output.')
        # Restitution does not map directly to MuJoCo solref. Leave contact compliance alone.
        # Undo the log feature floor for tiny markers. Only transfer the learned
        # multiplicative correction to the actual physical mass and inertia.
        original=m.body_mass[ids]
        ratio=props[:,0]/np.maximum(FEATURE_MASS_FLOOR,original)
        m.body_mass[ids]=np.where(original<FEATURE_MASS_FLOOR,original*ratio,props[:,0])
        m.body_inertia[ids]*=ratio[:,None]
        for b,friction in zip(ids,props[:,1]):
            m.geom_friction[m.geom_bodyid==b,0]=friction
        m.opt.gravity[2]=-gravity
        mj.mj_setConst(m,mj.MjData(m))
        wrench=None
        if use_field:
            wrench=np.zeros((len(ref),m.nbody,6))
            wrench[:,ids,:3]=(acc.cpu().numpy()@R.T)*m.body_mass[ids][None,:,None]
            wrench[:,ids,3:]=torque.cpu().numpy()@R.T
            require(np.isfinite(wrench).all(),'Nonfinite V2 field.')
        info=dict(weights=REPORT['weights'],parameters=REPORT['parameters'],device=torch.cuda.get_device_name(),
                  peakMiB=round(torch.cuda.max_memory_allocated()/2**20,2),
                  loadMs=round((loaded-start)*1000,3),modelMs=round((perf_counter()-loaded)*1000,3),
                  maxMassChange=float(abs(ratio-1).max()),gravity=gravity,
                  maxForce=float(abs(wrench[:,:,:3]).max()) if use_field else None)
    return wrench,info

