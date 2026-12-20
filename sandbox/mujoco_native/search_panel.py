"""Fixed M4 transfer tasks on additional dm_control XMLs. No runtime task adapters."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

from fetch_scenarios import CACHE, ROOT, URL

OUT=ROOT/'docs/evidence/afterimage-scenario-v2'
ARMS=['native','coarse','v2']
SEEDS=[3181,8117,17431]
BUDGET=49
STAGES=3
# Horizons in native ticks. Authored from model metadata, before solver comparisons.
PANEL={
    'acrobot': [(80,'Turn elbow to 40 degrees'),(100,'Lower site tip 30 cm'),
                (120,'Turn shoulder to -20 degrees and keep site tip above 2 m')],
    'point_mass': [(60,'Move pointmass 6 cm forward'),(75,'Set root_y to -8 cm'),
                   (80,'Set root_x to 5 cm and set root_y to -4 cm')],
    'fish': [(125,'Turn tail1 to 25 degrees'),(150,'Move torso at least 2 cm forward'),
             (200,'Turn tail_twist to -15 degrees and turn finleft_pitch to 20 degrees')],
    'manipulator': [(400,'Move hand 15 cm forward'),(500,'Turn arm_elbow to 35 degrees'),
                    (650,'Touch the ball')],
    'stacker': [(450,'Turn arm_wrist to -40 degrees'),(500,'Move hand at least 20 cm forward'),
                (600,'Bring hand within 15 cm of box0')],
    'humanoid': [(90,'Move torso 5 cm forward'),(100,'Turn right_knee to -35 degrees'),
                 (120,'Move torso at least 5 cm forward and keep head above 1.25 m')],
    'quadruped': [(90,'Move torso at least 5 cm forward'),(100,'Turn knee_front_left to 30 degrees'),
                  (120,'Move torso 8 cm forward and keep torso above 25 cm')],
    'humanoid_CMU': [(125,'Turn ltibiarx to 30 degrees'),(175,'Move root 5 cm forward'),
                     (200,'Move root at least 5 cm forward and keep root above 70 cm')]
}


def sources():
    OUT.mkdir(exist_ok=True,parents=True)
    lock=OUT/'sources.json'
    expected=json.loads(lock.read_bytes())['files'] if lock.exists() else None
    def get(f):
        p=CACHE/f
        if not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            with urlopen(URL+f,timeout=25) as r:
                p.write_bytes(r.read())
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if expected and expected[f]!=digest:
            raise ValueError('Hash mismatch for '+f)
        return f,digest
    with ThreadPoolExecutor(4) as pool:
        files=dict(pool.map(get,[n+'.xml' for n in PANEL]+['common/'+n+'.xml' for n in ['skybox','materials','visual']]))
    if not expected:
        lock.write_text(json.dumps(dict(url=URL,files=files),indent=2)+'\n')


if __name__=='__main__':
    sources()
    from test_scenarios import Session, package, compile_prompt
    for name,cases in PANEL.items():
        s=Session(package(CACHE/(name+'.xml'),sorted((CACHE/'common').glob('*.xml'))))
        for _,prompt in cases:
            print(name,compile_prompt(s,prompt)['goal'])

