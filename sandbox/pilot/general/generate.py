"""Isolated simulator workers. Generate observations and offline evaluations only."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import json
from protocol import HERE, OUT, SPLITS, digest, jobs, validate

def run(group):
    engine,i,panel=group
    tmp=OUT/f'{engine}-{i}.json'
    tmp.write_text(json.dumps(panel))
    args=['node','rapier.mjs'] if engine=='rapier' else [sys.executable,'-B','motors.py']
    with (OUT/f'{engine}-{i}.log').open('w') as log:
        subprocess.run([*args,str(tmp)],cwd=HERE,stdout=log,check=True)

def generate(engine,splits,resume=False):
    validate()
    pending=[]
    for split in splits:
        folder=OUT/'raw'/split
        folder.mkdir(exist_ok=True,parents=True)
        for j in jobs(split):
            if engine!=('mujoco' if j['engine']=='mujoco' else 'rapier'):continue
            dest=folder/(digest(j)+'.jsonl')
            if resume and dest.is_file():
                with dest.open('rb') as f:n=sum(1 for line in f)
                if n==(7 if split=='imports' else 1+2*sum(map(len,j['starts']))):continue
            pending.append(dict(j,path=str(dest)))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,[(engine,i,pending[i::4]) for i in range(4) if pending[i::4]]))
    print(engine,len(pending),'worlds generated')

if __name__=='__main__':
    for e in ['rapier','mujoco']:
        if e in sys.argv or 'all' in sys.argv:
            generate(e,[a for a in sys.argv if a in SPLITS+['imports']] or ['imports',*SPLITS],'--resume' in sys.argv)
