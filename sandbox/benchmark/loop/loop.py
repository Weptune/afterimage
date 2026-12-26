"""python3 benchmark/loop/loop.py FROM TO OUT.json. The whole loop on made-up desks: film a ball that rolls down a ramp, let
Afterimage learn from the film, mark a spot, let the ball go where it says, film that too, and let Afterimage judge it. The
world is MuJoCo; Afterimage sees only the two films, the size of the ball and the spot."""
import json, math, os, subprocess, sys, tempfile
import numpy as np
from setup import camera, desk, line, run
from film import film, shift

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
    b = f'{folder}/{seed}-b.mp4'; move = (r.normal(0, .003), 1 + r.normal(0, .004), *r.normal(0, 5, 2)); film(b, d, tries['ours'], int(r.integers(6, 25)), seed + 1, move)
    j = ask(op='judge', film=b, first=a, promise=said['promise']); row['judge'] = {k: j.get(k) for k in ('hand', 'asked', 'given', 'within', 'held', 'still', 'lined', 'says', 'failed')}; row['hand'] = hand
    return row

if __name__ == '__main__':
    lo, hi, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rows = []; keep = os.environ.get('KEEP'); folder = keep or tempfile.mkdtemp()
    for seed in range(lo, hi):
        w = one(seed, folder); rows.append(w); j = w.get('judge') or {}
        print(seed, w['kind'], f"{w['fps']}fps", w.get('judged'), 'FAILED ' + w['failed'] if w.get('failed') else '' if w.get('works') else 'no way: ' + str(w['says']), '' if 'ours' not in w else f"goal {100 * w['goal']:.1f} off mm: ours {1000 * w['ours']['off']:.1f} (exact hand {1000 * w['exact']:.1f}), length {1000 * w['length']['off']:.1f}, height {1000 * w['height']['off']:.1f}, spread {1000 * w['spread'] if w['spread'] else math.nan:.1f}, judged off {1000 * j['asked'] if j.get('asked') is not None else math.nan:.1f} hand {1000 * j['hand'] if j.get('hand') is not None else math.nan:.1f}/{1000 * -w['hand']:.1f}", flush=True)
        if not keep: [os.remove(f'{folder}/{seed}-{x}.mp4') for x in 'ab' if os.path.exists(f'{folder}/{seed}-{x}.mp4')]
        json.dump(rows, open(out, 'w'), default=float)
