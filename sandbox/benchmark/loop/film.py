"""Draws a run on a made-up desk as a film from a phone: perspective, grain, blur from movement, a hand that lets go, H.264.
Everything that does not move is drawn once."""
import json, math, subprocess, sys
import cv2, numpy as np
from setup import camera, desk, line, run

W, H = 1280, 800
def cloud(r, sizes, w=W, h=H):
    out = np.zeros((h, w), np.float32)
    for s, a in sizes: out += a * cv2.resize(r.random((max(2, h // s), max(2, w // s))).astype(np.float32) - .5, (w, h), interpolation=cv2.INTER_CUBIC)
    return out
def shift(d, move): 
    """A phone that was put back almost in the same place: turned a little, moved a little."""
    a, k, dx, dy = move; return np.float32([[k * math.cos(a), -k * math.sin(a), dx], [k * math.sin(a), k * math.cos(a), dy]])

def back(d, cup=None):
    r = np.random.default_rng(d['seed'] + 10 ** 6); pick = lambda *c: np.array(c[int(r.integers(len(c)))], np.float32)
    img = np.repeat((pick((205, 208, 212), (150, 175, 190), (190, 180, 160), (90, 95, 105)))[None, None], H, 0).repeat(W, 1)
    img += cloud(r, [(200, 40), (40, 8), (6, 4)])[..., None]
    # Things on the wall and behind the desk.
    see = lambda x, z, y: camera(d, np.array([[x, z, y]], float))[0, :2]
    for _ in range(int(r.integers(2, 7))):
        x, z, w, h = r.uniform(-.5, 1), r.uniform(.03, .5), r.uniform(.03, .25), r.uniform(.03, .25); q = np.array([see(*p, .35) for p in ((x, z), (x + w, z), (x + w, z + h), (x, z + h))]); cv2.fillPoly(img, [np.int32(q * 16)], r.uniform(30, 230, 3).tolist(), cv2.LINE_AA, 4)
    wood = pick((95, 140, 185), (60, 90, 130), (175, 185, 190), (70, 75, 80), (110, 120, 60)); n = 60; grain = cloud(r, [(3, 14), (24, 14), (90, 20)], 800, 800)
    grain = cv2.resize(grain[:, ::8], (800, 800)) if r.random() < .6 else grain; tex = np.clip(wood + grain[..., None], 0, 255).astype(np.float32)
    def sheet(a, b, y0, y1, tex):
        q = np.float32([see(*a, y1), see(*b, y1), see(*b, y0), see(*a, y0)]); h, w = tex.shape[:2]; M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q); on = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_AREA)[..., None]; img[:] = img * (1 - on) + on * cv2.warpPerspective(tex, M, (W, H))
    end = d.get('edge') or 1.6
    if d.get('edge'):
        f = -d['fall']; floor = np.clip(pick((120, 125, 130), (90, 110, 140), (60, 75, 85)) + cloud(r, [(5, 10), (50, 16)], 800, 400)[..., None], 0, 255).astype(np.float32); sheet((-1.5, f), (3, f), -.4, .9, floor)
        q = np.float32([see(end - .1, -.02, .25), see(end - .05, -.02, .25), see(end - .05, f, .25), see(end - .1, f, .25)]); cv2.fillPoly(img, [np.int32(q * 16)], (wood * .5).tolist(), cv2.LINE_AA, 4)
    sheet((-.75, 0), (end, 0), -.28, .3, tex); front = tex * .55; q = np.float32([see(-.75, 0, -.28), see(end, 0, -.28), see(end, -.04, -.28), see(-.75, -.04, -.28)]); cv2.fillPoly(img, [np.int32(q * 16)], front.mean((0, 1)).tolist(), cv2.LINE_AA, 4)
    pts, card = line(d), pick((60, 110, 160), (200, 205, 210), (60, 60, 160), (120, 80, 40)); plain = np.clip(card + cloud(r, [(4, 10), (60, 12)], 300, 200)[..., None], 0, 255).astype(np.float32)
    for a, b in zip(pts[:-1], pts[1:]):
        sheet(a, b, -.05, .05, plain); q = np.float32([see(*a, -.05), see(*b, -.05), see(b[0], b[1] - .006, -.05), see(a[0], a[1] - .006, -.05)]); cv2.fillPoly(img, [np.int32(q * 16)], (card * .5).tolist(), cv2.LINE_AA, 4)
    # Something that holds the ramp up.
    x, z = pts[0]; q = np.float32([see(x + .01, z - .006, -.03), see(x + .05, z - .02, -.03), see(x + .05, 0, -.03), see(x + .01, 0, -.03)]); cv2.fillPoly(img, [np.int32(q * 16)], r.uniform(40, 200, 3).tolist(), cv2.LINE_AA, 4)
    if cup is not None:
        f, w = -d['fall'], d['wide'] / 2; q = np.float32([see(cup - w, f + d['cup'], 0), see(cup + w, f + d['cup'], 0), see(cup + .75 * w, f, 0), see(cup - .75 * w, f, 0)]); cv2.fillPoly(img, [np.int32(q * 16)], (230, 225, 235), cv2.LINE_AA, 4)
    if not d.get('edge') and r.random() < .5: # a tape measure or a ruler on the table
        for i in range(60): a, b = see(.02 + i * .01, 0, -.12), see(.02 + i * .01, 0, -.12 + (.03 if i % 5 == 0 else .015)); cv2.line(img, np.int32(a * 16), np.int32(b * 16), (30, 30, 30), 1, cv2.LINE_AA, 4)
    return np.clip(img, 0, 255)

def looks(d):
    r = np.random.default_rng(d['seed'] + 2 * 10 ** 6); c = np.array([(40, 40, 200), (30, 140, 240), (60, 200, 230), (200, 90, 30), (60, 160, 60), (235, 235, 240), (35, 35, 40), (150, 60, 170)][int(r.integers(8))], np.float32); return c, r.random() < .6, r.random() < .5
def ball(d, turn, big=160):
    """The ball seen from the front, with a mark that turns with it."""
    c, marked, _ = looks(d); y, x = np.mgrid[-1:1:big * 1j, -1:1:big * 1j].astype(np.float32); r2 = x * x + y * y; z = np.sqrt(np.clip(1 - r2, 0, 1)); light = .45 + .6 * np.clip(-.4 * x - .6 * y + .65 * z, 0, 1); a, b = math.cos(turn), math.sin(turn); u, v = x * a + y * b, -x * b + y * a
    paint = np.repeat(c[None, None], big, 0).repeat(big, 1)
    if marked: paint[np.abs(u) < .16] = np.array((250, 250, 250) if c.mean() < 170 else (60, 60, 160), np.float32); paint[(u - .55) ** 2 + v ** 2 < .03] = 30
    img = paint * light[..., None] + 255 * .55 * np.clip((-.4 * x - .6 * y + .69 * z - .95) / .05, 0, 1)[..., None] ** 2; return np.clip(img, 0, 255), np.clip((1 - np.sqrt(r2)) * big / 2 / 1.5, 0, 1)

def film(path, d, t, hold, seed, move=(0, 1, 0, 0), after=.6, cup=None):
    """t: rows (time, x, z) at 480 a second. Held for `hold` pictures first, then let go."""
    r = np.random.default_rng(seed); fps = d['camera']['fps']; step = 480 // fps; bg = back(d, cup); M = shift(d, move); w = np.clip(cv2.warpAffine(bg, M, (W, H), borderMode=cv2.BORDER_REPLICATE), 0, 255); R = d['size'] / 2; way = d['way']
    n = hold + (len(t) - 1) // step + 1 + int(after * fps); shutter = float(np.random.default_rng(d['seed'] + 3).uniform(.1, .5)); _, _, hand = looks(d); skin = np.array((120, 155, 205), np.float32)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', path]; p = subprocess.Popen(cmd, stdin=subprocess.PIPE); grain = [np.clip(r.normal(0, d['camera']['noise'], (H + 64, W + 64)), -30, 30).astype(np.float32) for _ in range(3)]; base = w.astype(np.uint8)
    where = lambda k: t[int(np.clip(k, 0, len(t) - 1))]
    truth = []
    for i in range(n):
        k = (i - hold) * step; sub = np.linspace(0, shutter * step, 6); spots = []
        for s in sub:
            f = np.clip(k + s, 0, len(t) - 1); a, b = int(f), min(int(f) + 1, len(t) - 1); q = t[a] + (t[b] - t[a]) * (f - a); u, v, s1 = camera(d, np.array([[q[1], q[2], 0.]]))[0]; u, v = M @ (u, v, 1); spots.append((u, v, s1 * R * move[1], q[1]))
        truth.append([round(float(np.mean([s[j] for s in spots])) / 2, 3) for j in (0, 1, 2)])
        x0 = int(min(s[0] - s[2] for s in spots)) - 40; x1 = int(max(s[0] + s[2] for s in spots)) + 40; y0 = int(min(s[1] - s[2] for s in spots)) - 60; y1 = int(max(s[1] + s[2] for s in spots)) + 14
        x0, x1, y0, y1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1); img = base.copy()
        inside = cup is not None and abs(where(k)[1] - cup) < d['wide'] / 2 and where(k)[2] < d['cup'] - d['fall']
        if x1 > x0 + 2 and y1 > y0 + 2 and not inside:
            part = w[y0:y1, x0:x1].copy(); acc = np.zeros_like(part); go = spots if abs(spots[-1][0] - spots[0][0]) > .6 else spots[:1]
            face, al = ball(d, way * spots[0][3] / R)
            for u, v, rad, _ in go:
                m = np.float32([[2 * rad / 160, 0, u - rad - x0], [0, 2 * rad / 160, v - rad - y0]]); A = cv2.warpAffine(al.astype(np.float32), m, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA)[..., None]; F = cv2.warpAffine(face.astype(np.float32), m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                sh = np.zeros(part.shape[:2], np.float32); cv2.ellipse(sh, (int((u - x0) * 16), int((v - y0 + rad * .98) * 16)), (int(rad * 14), int(rad * 3.5)), 0, 0, 360, 1, -1, cv2.LINE_AA, 4) if False else cv2.circle(sh, (int(u - x0) if where(k)[2] > -.05 else -999, int(v - y0 + rad)), max(1, int(rad * .8)), .35, -1, cv2.LINE_AA); sh = cv2.GaussianBlur(sh, (0, 0), max(1, rad * .25)); sh[:max(0, int(v - y0 + rad * .8))] = 0
                acc += (part * (1 - sh[..., None])) * (1 - A) + F * A
            img[y0:y1, x0:x1] = np.clip(acc / len(go), 0, 255)
        if hand:
            # A finger on top that lifts off when the ball is let go.
            u, v, rad, _ = spots[0] if k <= 0 else (*hold_at, 0); hold_at = (u, v, rad); up = max(0, k / 480) ** 2 * 6000 + (0 if k <= 0 else 0); tip = (u + 3 * math.sin(i / 7), v - rad - 6 - up); 
            if tip[1] > -30: over = img.astype(np.uint8); cv2.line(over, (int(tip[0] * 16), int(tip[1] * 16)), (int((tip[0] - way * 130) * 16), int((tip[1] - 420) * 16)), skin.tolist(), 34, cv2.LINE_AA, 4); img = over
        g = grain[i % 3]; a, b = r.integers(0, 64, 2); f = img.astype(np.float32); f += g[a:a + H, b:b + W, None]; p.stdin.write(cv2.convertScaleAbs(np.clip(f, 0, 255)).tobytes())
    p.stdin.close(); assert p.wait() == 0; json.dump(truth, open(path + '.json', 'w')); return n

if __name__ == '__main__':
    d = desk(int(sys.argv[1])); S = sum(p[0] for p in d['parts']); print(film(sys.argv[2], d, run(d, .7 * S), 12, 1), d['kind'], d['camera'])
