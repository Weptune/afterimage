"""python3 benchmark/loop/loop.py FROM TO OUT.json [cup]. The whole loop on made-up desks: film a ball that rolls down a ramp, let
Afterimage learn from the film, mark a spot, let the ball go where it says, film that too, and let Afterimage judge it. The
world is MuJoCo; Afterimage sees only the two films, the size of the ball and the spot."""
import json, math, os, subprocess, sys, tempfile
import numpy as np
from setup import camera, desk, line, run
from film import film as draw, shift

def film(path, *a, **k):
    """With REUSE set, films that are there already are not drawn again. With QUICK set, the second film is left out."""
    if not (os.environ.get('REUSE') and os.path.exists(path)): draw(path, *a, **k)
quick = bool(os.environ.get('QUICK'))

HAND = .0015  # nobody lets go exactly on the mark: the spread of a careful hand, in metres
node = subprocess.Popen(['node', os.path.join(os.path.dirname(__file__), 'loop.mjs')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def ask(**job): node.stdin.write(json.dumps(job, default=float) + '\n'); node.stdin.flush(); return json.loads(node.stdout.readline())

def where(d, M=None):
    """The middle of a ball held s metres up the ramp, in the picture, for many s: to find the s of a mark."""
    pts = line(d); R = d['size'] / 2; S = sum(p[0] for p in d['parts']); out = []
    segs = list(zip(pts[:-1], pts[1:]))
    for s in np.linspace(0, S, 800):
        left, k = s, len(segs) - 1; long = lambda k: math.dist(*segs[k])
        while k > 0 and left > long(k): left -= long(k); k -= 1
        a = math.atan2(segs[k][1][1] - segs[k][0][1], segs[k][1][0] - segs[k][0][0]); x, z = segs[k][1]; out.append((s, x - left * math.cos(a) - R * math.sin(a), z - left * math.sin(a) + R * math.cos(a)))
    o = np.array(out); return o[:, 0], camera(d, o[:, 1:])[:, :2] / 2

def one(seed, folder):
    d = desk(seed); r = np.random.default_rng(seed + 9 * 10 ** 6); S = sum(p[0] for p in d['parts']); row = dict(seed=seed, kind=d['kind'], size=d['size'], fps=d['camera']['fps'], long=S)
    wide = 1280 / 2; share = r.uniform(.85, 1); t = run(d, share * S); a = f'{folder}/{seed}-a.mp4'; film(a, d, t, int(r.integers(6, 25)), seed); row['share'] = share; row['first'] = t[-1][1]
    got = ask(op='learn', film=a, size=d['size']); 
    if 'failed' in got: row['failed'] = got['failed']; return row
    row.update(judged=got['judged'], fit=got['off'], px=got['px'])
    # A spot on the table that this ramp can reach, in the picture, clicked with a pixel or so of error.
    ends = [(s, run(d, s * S)[-1]) for s in (.25, 1)]; low, high = ends[0][1][1], ends[1][1][1]; goal = r.uniform(low, high); R = d['size'] / 2; spot = camera(d, np.array([[goal, R]]))[0, :2] / 2 + r.normal(0, .7, 2)
    if not 4 < spot[0] < wide - 4: goal = low + .5 * (goal - low); spot = camera(d, np.array([[goal, R]]))[0, :2] / 2
    # The click counts: that is what was asked for.
    xs = np.linspace(goal - .05, goal + .05, 401); goal = float(xs[np.argmin(np.abs(camera(d, np.c_[xs, np.full(401, R)])[:, 0] / 2 - spot[0]))]); row['goal'] = goal
    said = ask(op='ask', film=a, spot=spot.tolist()); row.update(works=said.get('works'), unseen=said.get('unseen'), spread=said.get('spread'), says=said.get('says'), failed=said.get('failed'))
    if not said.get('works'): return row
    s, uv = where(d); put = lambda p: float(s[np.argmin(np.hypot(*(uv - np.array(p)).T))]); hand = r.normal(0, HAND); tries = {}; above = np.linalg.norm(np.array(said['let_go']) - uv[-1]); row['above_the_ramp'] = bool(put(said['let_go']) >= s[-1] and above > 2)
    for name, p in (('ours', said['let_go']), ('length', said['length']), ('height', said['height'])):
        s0 = min(S, max(.003, put(p) + hand)); q = run(d, s0); tries[name] = q; row[name] = dict(let_go=s0, stop=q[-1][1], off=q[-1][1] - goal, end=bool(put(p) >= s[-1]))
    row['exact'] = float(run(d, put(said['let_go']))[-1][1] - goal)
    if quick: row['hand'] = hand; return row
    b = f'{folder}/{seed}-b.mp4'; move = (r.normal(0, .003), 1 + r.normal(0, .004), *r.normal(0, 5, 2)); film(b, d, tries['ours'], int(r.integers(6, 25)), seed + 1, move)
    j = ask(op='judge', film=b, first=a, promise=said['promise']); row['judge'] = {k: j.get(k) for k in ('hand', 'asked', 'given', 'within', 'held', 'still', 'lined', 'says', 'failed')}; row['hand'] = hand
    return row

def at(d, q):
    """Where the middle of the ball is when it is as low as the rim of the cup."""
    z = d['cup'] - d['fall']; k = np.argmax(q[:, 2] <= z); 
    if q[-1, 2] > z: return None
    a, b = q[k - 1], q[k]; return float(a[1] + (b[1] - a[1]) * (a[2] - z) / (a[2] - b[2]))

def two(seed, folder):
    """The same with a table that ends, and a cup on the floor."""
    d = desk(seed, True); r = np.random.default_rng(seed + 9 * 10 ** 6); S = sum(p[0] for p in d['parts']); row = dict(seed=seed, kind=d['kind'], size=d['size'], fps=d['camera']['fps'], long=S, fall=d['fall'])
    share = r.uniform(.85, 1); t = run(d, share * S); a = f'{folder}/{seed}-a.mp4'; film(a, d, t, int(r.integers(6, 25)), seed, after=.1); row['first'] = at(d, t)
    got = ask(op='learn', film=a, size=d['size'])
    if 'failed' in got: row['failed'] = got['failed']; return row
    row.update(judged=got['judged'], fit=got['off'], px=got['px'], edge=got['end'], learned=got['says'])
    # Put the cup somewhere this ramp can reach.
    for low in (.3, .5, .7): 
        near = at(d, run(d, low * S))
        if near is not None and near > d['edge'] + .02: break
    goal = float(r.uniform(near, at(d, run(d, S)))); z = d['cup'] - d['fall']; spot = camera(d, np.array([[goal, z]]))[0, :2] / 2 + r.normal(0, .7, 2)
    xs = np.linspace(goal - .05, goal + .05, 401); goal = float(xs[np.argmin(np.abs(camera(d, np.c_[xs, np.full(401, z)])[:, 0] / 2 - spot[0]))]); row['goal'] = goal - d['edge']; d['wide'] = .08 + d['size']
    said = ask(op='ask', film=a, spot=spot.tolist()); row.update(works=said.get('works'), unseen=said.get('unseen'), spread=said.get('spread'), says=said.get('says'), failed=said.get('failed'))
    if not said.get('works'): return row
    s, uv = where(d); put = lambda p: float(s[np.argmin(np.hypot(*(uv - np.array(p)).T))]); hand = r.normal(0, HAND); tries = {}; row['above_the_ramp'] = bool(put(said['let_go']) >= s[-1] and np.linalg.norm(np.array(said['let_go']) - uv[-1]) > 2)
    for name in ('let_go', 'length', 'height', 'book'):
        if not said.get(name): row[name] = None; continue
        s0 = min(S, max(.003, put(said[name]) + hand)); q = run(d, s0); x = at(d, q); name = 'ours' if name == 'let_go' else name; tries[name] = q; row[name] = dict(let_go=s0, off=x - goal if x is not None else d['edge'] - goal, reached=x is not None, end=bool(put(said['let_go' if name == 'ours' else name]) >= s[-1]))
    q = at(d, run(d, put(said['let_go']))); row['exact'] = q - goal if q is not None else d['edge'] - goal; row['caught'] = abs(row['ours']['off']) < .04
    if quick: row['hand'] = hand; return row
    b = f'{folder}/{seed}-b.mp4'; move = (r.normal(0, .003), 1 + r.normal(0, .004), *r.normal(0, 5, 2)); film(b, d, tries['ours'], int(r.integers(6, 25)), seed + 1, move, after=.1, cup=goal)
    j = ask(op='judge', film=b, first=a, promise=said['promise']); row['judge'] = {k: j.get(k) for k in ('hand', 'asked', 'given', 'within', 'held', 'still', 'lined', 'says', 'failed')}; row['hand'] = hand
    return row

if __name__ == '__main__':
    cup = 'cup' in sys.argv; lo, hi, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rows = []; keep = os.environ.get('KEEP'); folder = keep or tempfile.mkdtemp(); mm = lambda v: 'none' if v is None else f'{1000 * v:.1f}'
    for seed in range(lo, hi):
        w = (two if cup else one)(seed, folder); rows.append(w); j = w.get('judge') or {}; off = lambda k: mm((w.get(k) or {}).get('off'))
        print(seed, w['kind'], f"{w['fps']}fps", w.get('judged'), 'FAILED ' + w['failed'] if w.get('failed') else '' if w.get('works') else 'no way: ' + str(w['says']), '' if 'ours' not in w else f"goal {100 * w['goal']:.1f} cm, off mm: ours {off('ours')} (exact hand {mm(w['exact'])}), length {off('length')}, height {off('height')}, book {off('book')}, spread {mm(w['spread'])}, judged off {mm(j.get('asked'))} hand {mm(j.get('hand'))}/{mm(-w['hand'])}", flush=True)
        if not keep: [os.remove(f) for x in 'ab' for f in (f'{folder}/{seed}-{x}.mp4', f'{folder}/{seed}-{x}.mp4.json') if os.path.exists(f)]
        json.dump(rows, open(out, 'w'), default=float)
