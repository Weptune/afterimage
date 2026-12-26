"""Made-up desks for the test of the whole loop, in MuJoCo, which shares no code with Afterimage. Everything follows from a seed.
A ball is let go on a ramp, rolls down and out over a table. The camera is a real one: it sees things in perspective, is
a little crooked, bends straight lines a little, and has noise and motion blur."""
import json, math, sys, subprocess, os
import numpy as np, mujoco

def desk(seed, cup=False):
    r = np.random.default_rng(seed); u = r.uniform
    kind = ['straight', 'curved', 'steps'][seed % 3]
    size = float(u(.016, .07)); solid = r.random() < .6
    # How far it comes is a matter of height and drag: a ball let go 3 cm up stops after 60 cm if the table takes a twentieth of
    # its weight. So first choose the table (a cloth, a carpet, bare wood) and how far it should go, then the ramp.
    soft, far = float(np.exp(u(math.log(.02), math.log(.13)))), float(u(.35, .7)); high = soft * far
    if kind == 'straight': shape = [(1., float(u(6, 20)))]
    elif kind == 'curved': a, n = float(u(12, 28)), 14; shape = [(1 / n, a * (1 - (i + .5) / n)) for i in range(n)]
    else: a = float(u(10, 22)); shape = [(.5, a), (.5, float(u(.25, .5)) * a)]
    rise = sum(l * math.sin(math.radians(a)) for l, a in shape); long = min(.5, max(.12, high / rise)); parts = [(l * long, a) for l, a in shape]
    d = dict(seed=seed, kind=kind, size=size, inertia=.4 if solid else .667, parts=parts, mass=float(500 * size ** 3 * (1 if solid else .3) + .002),
                drag_ramp=float(u(.002, .01)) * size / 2, drag_table=soft * size / 2, grip=float(u(.35, .9)), tilt=float(r.normal(0, .15)), way=int(r.choice([-1, 1])),
                camera=dict(far=float(u(1.1, 1.9)), yaw=float(r.normal(0, 2)), pitch=float(u(0, 5)), roll=float(r.normal(0, .8)), bend=float(r.normal(0, .02)), noise=float(u(1.5, 5)), fps=int(r.choice([30, 60, 60, 120]))))
    if cup:
        # The table ends, and there is a cup on the floor. Any ramp will do that lets the ball reach the edge from a quarter of the way up.
        d['drag_table'] = min(d['drag_table'], .05 * size / 2); d['edge'] = float(u(.08, .3)); d['fall'] = float(u(.35, .8)); d['cup'] = float(u(.06, .12)); least = d['drag_table'] / (size / 2) * d['edge'] * 4 / rise * 1.3; long = min(.5, max(.12, float(u(.05, .14)) / rise, least)); d['parts'] = [(l * long, a) for l, a in shape]
        d['camera']['view'] = max(1.6 * (d['fall'] + long * rise + .2), long + d['edge'] + .75 + .1); d['camera']['far'] = float(u(1.2, 1.6)) * d['camera']['view']; d['camera']['pitch'] = float(u(-3, 3))
    return d

def line(d):
    """The surface as a line from the top of the ramp to far out on the table: points (x, z) in metres."""
    pts, x, z = [], 0., 0.
    for long, deg in reversed(d['parts']): pts.append((x, z)); x -= long * math.cos(math.radians(deg)); z += long * math.sin(math.radians(deg))
    pts.append((x, z)); pts.reverse(); return pts

def run(d, s0, seconds=12., dt=1 / 4000, every=1 / 480):
    """Let go from rest, s0 metres up the ramp from its foot, measured along the surface. Places of the middle over time."""
    pts = line(d); R = d['size'] / 2; geoms = ''; up = 0
    segs = list(zip(pts[:-1], pts[1:]))
    for i, ((x0, z0), (x1, z1)) in enumerate(segs):
        a = math.atan2(z1 - z0, x1 - x0); L = math.hypot(x1 - x0, z1 - z0) / 2; t = .01; cx, cz = (x0 + x1) / 2 + t * math.sin(a), (z0 + z1) / 2 - t * math.cos(a)
        geoms += f'<geom type="box" size="{L} .1 {t}" pos="{cx} 0 {cz}" euler="0 {-math.degrees(a)} 0" friction="{d["grip"]}  .001 {d["drag_ramp"]}"/>'
    e = d.get('edge'); half = (e + .02) / 2 if e else 2
    geoms += f'<geom type="box" size="{half} .3 .01" pos="{half - (.02 if e else .01)} 0 -.01" friction="{d["grip"]} .001 {d["drag_table"]}"/>'
    if e: geoms += f'<geom type="box" size="3 1 .02" pos="1 0 {-d["fall"] - .02}" friction=".6 .001 .0001"/>'
    # Where it starts: s0 up from the foot.
    left = s0; k = len(segs) - 1
    while k > 0 and left > math.hypot(segs[k][1][0] - segs[k][0][0], segs[k][1][1] - segs[k][0][1]): left -= math.hypot(segs[k][1][0] - segs[k][0][0], segs[k][1][1] - segs[k][0][1]); k -= 1
    (x0, z0), (x1, z1) = segs[k]; a = math.atan2(z1 - z0, x1 - x0); sx, sz = x1 - left * math.cos(a), z1 - left * math.sin(a); px, pz = sx - R * math.sin(a), sz + R * math.cos(a)
    I = d['inertia'] * d['mass'] * R * R; g = 9.81; ti = math.radians(d['tilt'])
    xml = f'''<mujoco><compiler angle="degree"/><option timestep="{dt}" gravity="{g * math.sin(ti)} 0 {-g * math.cos(ti)}" integrator="implicitfast" cone="elliptic" impratio="10"/><default><geom condim="6" solref=".002 1" solimp=".95 .99 .0005"/></default><worldbody>{geoms}
    <body pos="{px} 0 {pz + 1e-5}"><freejoint/><inertial pos="0 0 0" mass="{d['mass']}" diaginertia="{I} {I} {I}"/><geom type="sphere" size="{R}" friction="{d['grip']} .001 .00001"/></body></worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml); q = mujoco.MjData(m); n = round(every / dt); out = [(0, *q.qpos[[0, 2]])]; still = 0
    for i in range(int(seconds / every)):
        for _ in range(n): mujoco.mj_step(m, q)
        out.append(((i + 1) * every, q.qpos[0], q.qpos[2])); still = still + 1 if abs(q.qvel[0]) < 2e-4 else 0
        if still > .3 / every: break
        if e and q.qpos[2] < -d['fall'] + R + .002: break
    return np.array(out)

def camera(d, pts):
    """A pinhole camera in front of the desk that looks at the middle of what will be seen."""
    c = d['camera']; X = np.array([p[0] for p in line(d)]); left = X.min() - .06; wide = c['view'] = c.get('view') or float(-left + .95); f = 1280 * c['far'] / wide
    mx, mz = (left + wide / 2, .12) if not d.get('edge') else (left + wide / 2, (max(p[1] for p in line(d)) + .12 - d['fall'] - .05) / 2); ya, pi, ro = map(math.radians, (c['yaw'], c['pitch'], c['roll']))
    P = np.c_[pts[:, 0] - mx, np.zeros(len(pts)) if pts.shape[1] < 3 else pts[:, 2], pts[:, 1] - mz]
    # The camera sits at distance `far`, turned a little about each axis around the middle of the scene.
    Rz = np.array([[math.cos(ya), -math.sin(ya), 0], [math.sin(ya), math.cos(ya), 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, math.cos(pi), -math.sin(pi)], [0, math.sin(pi), math.cos(pi)]])
    Q = P @ Rz.T @ Rx.T; deep = c['far'] + Q[:, 1]; u, v = Q[:, 0] / deep, -Q[:, 2] / deep; r2 = (u * u + v * v) / (640 / f) ** 2; k = 1 + c['bend'] * r2; u, v = u * k, v * k
    x, y = u * math.cos(ro) - v * math.sin(ro), u * math.sin(ro) + v * math.cos(ro); x = x * f; y = y * f
    if d['way'] < 0: x = -x
    return np.c_[640 + x, 400 + y, f / deep]

if __name__ == '__main__':
    d = desk(int(sys.argv[1])); s = sum(p[0] for p in d['parts']); 
    for share in (.4, .6, .9):
        t = run(d, share * s); print(d['kind'], round(d['size'], 3), 'from', round(share * s, 3), 'stops', t[-1].round(3))
