"""Draws a run on a made-up course as a film from a phone: perspective, grain, blur from movement, a finger that lets go, H.264."""
import json, math, os, subprocess, sys
import cv2, numpy as np
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'loop'))
import importlib.util
def other(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
here = os.path.dirname(os.path.abspath(__file__)); own = other('course_setup', os.path.join(here, 'setup.py')); course, run = own.course, own.run
W, H = 1280, 800

def view(c):
    """Where the phone stands. Everything the ball is meant to touch is in the picture."""
    r = np.random.default_rng(c['seed'] + 5 * 10 ** 6); P = c['planks'][:-1]; xs = [q[0] for p in P for q in (p['a'], p['b'])]; zs = [q[1] for p in P for q in (p['a'], p['b'])] + [c['floor']]; way = 1 if c['planks'][-2]['b'][0] > c['planks'][-2]['a'][0] else -1
    x0, x1 = min(xs) - .05 - (.25 if way < 0 else 0), max(xs) + .05 + (.25 if way > 0 else 0); z0, z1 = min(zs) - .05, max(zs) + .1; mx, mz = (x0 + x1) / 2, (z0 + z1) / 2; focal = float(r.uniform(1000, 1250)); far = max((x1 - x0) * focal / W, (z1 - z0) * focal / H) * float(r.uniform(1.02, 1.2)); a = lambda s: math.radians(float(r.normal(0, s)))
    yaw, pitch, roll = a(1.5), a(1.5), a(.8); cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    def see(p):
        """(x, z, y) with y away from the phone, to pixels and pixels a metre."""
        p = np.atleast_2d(np.asarray(p, float)); X, Z, Y = p[:, 0] - mx, p[:, 1] - mz, p[:, 2]; X, Y = X * cy - Y * sy, X * sy + Y * cy; Z, Y = Z * cp - Y * sp, Z * sp + Y * cp; X, Z = X * cr - Z * sr, X * sr + Z * cr; s = focal / (far + Y); return np.stack([W / 2 + X * s, H / 2 - Z * s, s], 1)
    return see

def cloud(r, sizes, w=W, h=H):
    out = np.zeros((h, w), np.float32)
    for s, a in sizes: out += a * cv2.resize(r.random((max(2, h // s), max(2, w // s))).astype(np.float32) - .5, (w, h), interpolation=cv2.INTER_CUBIC)
    return out
def back(c, see, planks):
    r = np.random.default_rng(c['seed'] + 10 ** 6); pick = lambda *q: np.array(q[int(r.integers(len(q)))], np.float32); img = np.zeros((H, W, 3), np.float32) + pick((205, 208, 212), (150, 175, 190), (190, 180, 160), (90, 95, 105)) + cloud(r, [(200, 40), (40, 8), (6, 4)])[..., None]
    poly = lambda pts, col: cv2.fillPoly(img, [np.int32(see(pts)[:, :2] * 16)], col, cv2.LINE_AA, 4); lo, hi = planks[0]['a'][0] - .6, planks[0]['a'][0] + 1
    for _ in range(int(r.integers(1, 6))): x, z, w, h = r.uniform(lo, hi), r.uniform(c['floor'], .2), r.uniform(.03, .2), r.uniform(.03, .2); poly([(x, z, .3), (x + w, z, .3), (x + w, z + h, .3), (x, z + h, .3)], r.uniform(30, 230, 3).tolist())
    def sheet(a, b, y0, y1, tex):
        h, w = tex.shape[:2]; q = see([(*a, y1), (*b, y1), (*b, y0), (*a, y0)])[:, :2].astype(np.float32); M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q); on = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_AREA)[..., None]; img[:] = img * (1 - on) + on * cv2.warpPerspective(tex, M, (W, H))
    f = planks[-1]; wood = pick((95, 140, 185), (60, 90, 130), (175, 185, 190), (70, 75, 80), (110, 120, 60)); tex = np.clip(wood + cloud(r, [(3, 14), (24, 14), (90, 20)], 800, 400)[..., None], 0, 255).astype(np.float32); a, b = (max(f['a'][0], lo - .6), f['a'][1]), (min(f['b'][0], hi + .6), f['b'][1]); sheet(a, b, -.25, .3, tex); poly([(*a, -.25), (*b, -.25), (b[0], b[1] - .5, -.25), (a[0], a[1] - .5, -.25)], (wood * .55).tolist())
    card = pick((60, 110, 160), (200, 205, 210), (60, 60, 160), (120, 80, 40)); deep = float(r.uniform(.004, .012))
    for p in planks[:-1]:
        a, b = p['a'], p['b']; stand = r.uniform(40, 200, 3).tolist(); L = math.dist(a, b); own = np.clip(card + r.normal(0, 12, 3) + cloud(r, [(4, 10), (60, 12)], 300, 60)[..., None], 0, 255).astype(np.float32)
        for s in (.15, .85): x, z = a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s; poly([(x - .006, z - deep, .045), (x + .006, z - deep, .045), (x + .006, c['floor'], .045), (x - .006, c['floor'], .045)], stand)
        # Seen from below, it is the underside that shows and not the top.
        c0 = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - deep); low = deep if see([(*c0, .04)])[0][1] > see([(*c0, -.04)])[0][1] else 0
        sheet((a[0], a[1] - low), (b[0], b[1] - low), -.04, .04, own); poly([(*a, -.04), (*b, -.04), (b[0], b[1] - deep, -.04), (a[0], a[1] - deep, -.04)], (own.mean((0, 1)) * .55).tolist())
    return np.clip(img, 0, 255)
def ball(c, turn, big=160):
    r = np.random.default_rng(c['seed'] + 2 * 10 ** 6); col = np.array([(40, 40, 200), (30, 140, 240), (60, 200, 230), (200, 90, 30), (60, 160, 60), (235, 235, 240), (35, 35, 40), (150, 60, 170)][int(r.integers(8))], np.float32); marked = r.random() < .6
    y, x = np.mgrid[-1:1:big * 1j, -1:1:big * 1j].astype(np.float32); r2 = x * x + y * y; z = np.sqrt(np.clip(1 - r2, 0, 1)); light = .45 + .6 * np.clip(-.4 * x - .6 * y + .65 * z, 0, 1); a, b = math.cos(turn), math.sin(turn); u, v = x * a + y * b, -x * b + y * a; paint = np.repeat(col[None, None], big, 0).repeat(big, 1)
    if marked: paint[np.abs(u) < .16] = np.array((250, 250, 250) if col.mean() < 170 else (60, 60, 160), np.float32); paint[(u - .55) ** 2 + v ** 2 < .03] = 30
    return np.clip(paint * light[..., None] + 140 * np.clip((-.4 * x - .6 * y + .69 * z - .95) / .05, 0, 1)[..., None] ** 2, 0, 255), np.clip((1 - np.sqrt(r2)) * big / 2 / 1.5, 0, 1)

def film(path, c, t, hold=14, seed=1, planks=None, after=.4):
    """t: rows (time, x, z) at 480 a second. Returns the middle of the ball in each picture, in pixels of a film 640 wide."""
    see = view(c); r = np.random.default_rng(seed); o = np.random.default_rng(c['seed'] + 3); shutter, noise, hand = float(o.uniform(.1, .5)), float(o.uniform(2, 7)), o.random() < .5; fps = c['fps']; step = 480 // fps; bg = back(c, see, planks or c['planks']); R = c['size'] / 2; way = np.sign(c['planks'][0]['b'][0] - c['planks'][0]['a'][0])
    n = hold + (len(t) - 1) // step + 1 + int(after * fps); cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', path]; p = subprocess.Popen(cmd, stdin=subprocess.PIPE); grain = [np.clip(r.normal(128, noise, (H + 64, W + 64, 1)), 0, 255).astype(np.uint8).repeat(3, 2) for _ in range(3)]; base = bg.astype(np.uint8); truth = []; skin = (120, 155, 205)
    for i in range(n):
        k = (i - hold) * step; spots = []
        for s in np.linspace(0, shutter * step, 6):
            f = float(np.clip(k + s, 0, len(t) - 1)); a, b = int(f), min(int(f) + 1, len(t) - 1); q = t[a] + (t[b] - t[a]) * (f - a); u, v, s1 = see((q[1], q[2], 0))[0]; spots.append((u, v, s1 * R, q[1]))
        truth.append([round(float(np.mean([s[j] for s in spots])) / 2, 3) for j in (0, 1, 2)]); x0 = max(0, int(min(s[0] - s[2] for s in spots)) - 12); x1 = min(W, int(max(s[0] + s[2] for s in spots)) + 12); y0 = max(0, int(min(s[1] - s[2] for s in spots)) - 12); y1 = min(H, int(max(s[1] + s[2] for s in spots)) + 12); img = base.copy()
        if x1 > x0 + 2 and y1 > y0 + 2:
            part = bg[y0:y1, x0:x1]; acc = np.zeros_like(part); moves = math.hypot(spots[-1][0] - spots[0][0], spots[-1][1] - spots[0][1]) > .6; go = spots if moves else spots[:1]; face, al = ball(c, spots[0][3] / R)
            for u, v, rad, _ in go: m = np.float32([[2 * rad / 160, 0, u - rad - x0], [0, 2 * rad / 160, v - rad - y0]]); A = cv2.warpAffine(al, m, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA)[..., None]; F = cv2.warpAffine(face, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); acc += part * (1 - A) + F * A
            img[y0:y1, x0:x1] = np.clip(acc / len(go), 0, 255)
        if hand:
            if k <= 0: held = spots[0]
            u, v, rad, _ = held; up = max(0, k / 480) ** 2 * 6000; tip = (u + 3 * math.sin(i / 7), v - rad - 6 - up)
            if tip[1] > -30: cv2.line(img, (int(tip[0] * 16), int(tip[1] * 16)), (int((tip[0] - way * 130) * 16), int((tip[1] - 420) * 16)), skin, 34, cv2.LINE_AA, 4)
        a, b = r.integers(0, 64, 2); p.stdin.write(cv2.addWeighted(img, 1, grain[i % 3][a:a + H, b:b + W], 1, -128).tobytes())
    p.stdin.close(); assert p.wait() == 0; return truth

def questions(c, see):
    """What is asked, and what really happens then: other places to let it go, and planks that were moved. In pixels of a film 640 wide."""
    r = np.random.default_rng(c['seed'] + 777); P = c['planks']; L = math.dist(P[0]['a'], P[0]['b']); share = float(np.random.default_rng(c['seed'] + 555).uniform(.75, .98)); dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0))[0][:2] / 2]; px = lambda t: [[round(float(a), 5), *dot(b, d)] for a, b, d in t[::4]]; ends = lambda p: [dot(*p['a']), dot(*p['b'])]
    out = [dict(kind='start', path=px(run(c, s * L))) for s in (.35, .5, .65, .8)]
    for _ in range(3):
        # One plank a few centimetres somewhere else and a few degrees steeper or flatter, let go from the same place.
        k = int(r.integers(0, len(P) - 1)); a, b = np.array(P[k]['a']), np.array(P[k]['b']); m, d = (a + b) / 2 + r.uniform(-.05, .05, 2), (b - a) / 2; w = math.radians(float(r.uniform(-6, 6))); d = np.array([d[0] * math.cos(w) - d[1] * math.sin(w), d[0] * math.sin(w) + d[1] * math.cos(w)])
        # The first one still has to go down.
        if k == 0 and d[1] > -.03 * abs(d[0]): d[1] = -.05 * abs(d[0])
        new = [dict(p) for p in P]; new[k].update(a=tuple(map(float, m - d)), b=tuple(map(float, m + d))); out.append(dict(kind='moved', plank=k, old=ends(P[k]), new=ends(new[k]), path=px(run(c, share * L, planks=new))))
    # The table is clicked under the first plank, where the ball would come down, again a few pixels off.
    mid = (P[0]['a'][0] + P[0]['b'][0]) / 2; table = [round(float(v + r.normal(0, 3)), 1) for v in dot(mid, c['floor'])]
    clicks = [[round(float(v + r.normal(0, 3)), 1) for v in np.mean(ends(p), 0)] for p in P[:-1]]; return dict(questions=out, planks=[ends(p) for p in P[:-1]], clicks=clicks, table=table)

if __name__ == '__main__':
    out = sys.argv[3]; os.makedirs(out, exist_ok=True); again = len(sys.argv) > 4  # a fourth word: only the questions, the film is there already
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        c = course(seed); see = view(c); L = math.dist(c['planks'][0]['a'], c['planks'][0]['b']); share = float(np.random.default_rng(seed + 555).uniform(.75, .98)); file = f'{out}/{seed}.json'
        truth = json.load(open(file))['truth'] if again else film(f'{out}/{seed}.mp4', c, run(c, share * L)[:int(4.2 * 480)], seed=seed)
        json.dump(dict(c=c, up=share * L, truth=truth, scale=float(see((0, 0, 0))[0][2]) / 2, **questions(c, see)), open(file, 'w')); print(seed, len(truth), flush=True)
