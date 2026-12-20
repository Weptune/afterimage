"""Precommit the Gen2 forward code, build independent instances and score once.
No training. Test families were known during design. The new instance seeds
were excluded from development and from the original frozen audit.
"""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import torch

from .runtime import Runtime, ROOT, DOC, public

DIR = ROOT/'sandbox/test-output/gen2-fresh'
OFFSET = 202612
SEEDS = 2
PILOT = ROOT/'sandbox/pilot/diverse'


def node(name,*args):
    env = dict(os.environ,DIVERSE_OUT=str(DIR),DIVERSE_TEST_OFFSET=str(OFFSET),DIVERSE_SEEDS=str(SEEDS))
    subprocess.run(['node',str(PILOT/name),*map(str,args)],cwd=ROOT,env=env,check=True)


def signatures():
    source = list(Path(__file__).parent.glob('*.py'))+[ROOT/'sandbox/pilot/gen2/solver.mjs']
    source += [PILOT/file for file in ('engine.mjs','protocol.mjs','arenas.mjs','metrics.mjs','evaluate.mjs','predict.mjs','build.mjs')]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source}


@torch.inference_mode()
def main():
    torch.manual_seed(31415)
    lock = DOC/'precommit.json'
    settings=dict(offset=OFFSET,count=SEEDS,seed=31415,code=signatures())
    if not lock.exists():
        lock.write_text(json.dumps(settings,indent=2)+'\n')
    if settings!=json.loads(lock.read_bytes()):
        raise RuntimeError('Forward code differs from the frozen check. Use new evidence and new seeds.')
    node('build.mjs','test')
    choices=Counter()
    with Runtime() as session, (DIR/'selected.jsonl').open('w') as stream:
        for key,q in public('test',DIR):
            paths=session.forecast(q,select=True)
            choices[session.choice]+=1
            print(json.dumps(dict(id=key,paths=paths),allow_nan=False,separators=(',',':')),file=stream)
    print('Candidates',choices,flush=True)
    for name in ('nominal','match'):
        node('predict.mjs',DIR/'test',name,DIR/(name+'.jsonl'))
    assert settings['code']==signatures()
    node('evaluate.mjs','test',DIR/'nominal.jsonl',DIR/'match.jsonl',DIR/'selected.jsonl','--report='+str(DOC/'fresh.json'))

if __name__=='__main__':
    main()
