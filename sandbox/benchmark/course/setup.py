"""Made-up courses for a ball: planks, a table, a floor. The ball rolls, falls, lands and bounces. In MuJoCo, which shares no code
with Afterimage. Everything follows from a seed. Lengths in metres, x to the right, z up."""
import math, sys
import numpy as np, mujoco

def course(seed):
    r = np.random.default_rng(seed); u = r.uniform; size = float(u(.016, .045)); solid = r.random() < .7; way = 1; planks = []; x, z = 0., 0.; n = int(r.integers(1, 4))
    # Planks one below the other. Each catches the ball that comes off the one above.
    for k in range(n):
        long, deg = float(u(.18, .42)), float(u(5, 18)) if k or n > 1 else float(u(8, 20)); a = math.radians(deg); x1, z1 = x + way * long * math.cos(a), z - long * math.sin(a)
        planks.append(dict(a=(x, z), b=(x1, z1), e=float(u(.15, .65)), drag=float(np.exp(u(math.log(.003), math.log(.03)))))); turn = r.random() < .55; drop = float(u(.06, .16)); gap = float(u(.0, .05))
        if turn: x, z, way = x1 + way * float(u(.08, .2)), z1 - drop, -way
        else: x, z = x1 + way * gap, z1 - drop
    floor = min(p['b'][1] for p in planks) - float(u(.08, .3)); xs = [q for p in planks for q in (p['a'][0], p['b'][0])]; lo, hi = min(xs) - .5, max(xs) + .5
    planks.append(dict(a=(lo - 1, floor), b=(hi + 1, floor), e=float(u(.2, .7)), drag=float(np.exp(u(math.log(.01), math.log(.06))))))
    return dict(seed=seed, size=size, inertia=.4 if solid else .667, planks=planks, floor=floor, grip=float(u(.35, .9)), fps=int(r.choice([60, 60, 120])))

def run(c, up, seconds=6., dt=1 / 38400, every=1 / 480, planks=None):
    """Let go from rest `up` metres above the lower end of the first plank, measured along it. Rows: time, x, z of the middle of the ball."""
    R = c['size'] / 2; geoms = pairs = ''; P = planks or c['planks']; k = 8e6; t = .004
    for i, p in enumerate(P):
        (x0, z0), (x1, z1) = p['a'], p['b']; a = math.atan2(z1 - z0, x1 - x0); a = a if abs(a) < math.pi / 2 else a - math.copysign(math.pi, a); L = math.hypot(x1 - x0, z1 - z0) / 2; cx, cz = (x0 + x1) / 2 + t * math.sin(a), (z0 + z1) / 2 - t * math.cos(a)
        q = math.log(p['e']); zeta = -q / math.sqrt(math.pi ** 2 + q * q); geoms += f'<geom name="p{i}" type="box" size="{L} .05 {t}" pos="{cx} 0 {cz}" euler="0 {-math.degrees(a)} 0"/>'
        # Friction works much faster than a knock lasts, as between hard things. Otherwise how well it grips would depend on how well it bounces.
        pairs += f'<pair geom1="p{i}" geom2="ball" condim="6" friction="{c["grip"]} {c["grip"]} .001 {p["drag"] * R} {p["drag"] * R}" solref="{-k} {-2 * zeta * math.sqrt(k)}" solreffriction=".0001 1" solimp=".99 .999 .0001"/>'
    (x0, z0), (x1, z1) = P[0]['a'], P[0]['b']; L = math.hypot(x1 - x0, z1 - z0); d = ((x1 - x0) / L, (z1 - z0) / L); n = (-d[1], d[0]) if d[0] > 0 else (d[1], -d[0]); sx, sz = x1 - up * d[0] + R * n[0], z1 - up * d[1] + R * n[1]
    m = .5 * c['size'] ** 3 * 1000; I = c['inertia'] * m * R * R
    xml = f'''<mujoco><compiler angle="degree"/><option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/><default><geom contype="0" conaffinity="0"/></default><worldbody>{geoms}
    <body pos="{sx} 0 {sz + 1e-6}"><freejoint/><inertial pos="0 0 0" mass="{m}" diaginertia="{I} {I} {I}"/><geom name="ball" type="sphere" size="{R}"/></body></worldbody><contact>{pairs}</contact></mujoco>'''
    M = mujoco.MjModel.from_xml_string(xml); D = mujoco.MjData(M); step = round(every / dt); out = [(0, *D.qpos[[0, 2]])]; still = 0
    for i in range(int(seconds / every)):
        for _ in range(step): mujoco.mj_step(M, D)
        out.append(((i + 1) * every, D.qpos[0], D.qpos[2])); still = still + 1 if np.abs(D.qvel[[0, 2]]).max() < 5e-4 else 0
        if still > .3 / every or abs(D.qpos[0]) > 3: break
    return np.array(out)

if __name__ == '__main__':
    import time
    for s in map(int, sys.argv[1:]):
        c = course(s); L = math.dist(c['planks'][0]['a'], c['planks'][0]['b']); t0 = time.time(); t = run(c, .85 * L); print(s, len(c['planks']) - 1, 'planks', c['size'], 'steps', len(t), round(time.time() - t0, 1), 's end', t[-1].round(3)); print(' '.join(f'{a:.2f},{b:.2f}' for _, a, b in t[::24]))
