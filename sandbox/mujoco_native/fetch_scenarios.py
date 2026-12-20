"""Cache pinned public MJCF test inputs only. No executable upstream code."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import time

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'sandbox/test-output/scenarios'
DOC=ROOT/'docs/evidence/afterimage-scenarios'
COMMIT='45eab8c8187dcc87cb460cceb336c6da6a363226'
URL='https://raw.githubusercontent.com/google-deepmind/dm_control/'+COMMIT+'/dm_control/suite/'
MODELS=['cartpole','pendulum','finger','reacher','ball_in_cup','walker','cheetah','hopper']
FILES=[n+'.xml' for n in MODELS]+['common/'+n+'.xml' for n in ['skybox','visual','materials']]


def fetch(f):
    dest=CACHE/f
    for i in range(3):
        try:
            with urlopen(URL+f,timeout=15) as r:
                data=r.read()
            break
        except OSError:
            if i==2:
                raise
            time.sleep(1)
    digest=hashlib.sha256(data).hexdigest()
    if (DOC/'sources.json').exists():
        assert json.loads((DOC/'sources.json').read_bytes())['files'][f]==digest
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(data)
    return f,digest


if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        files=dict(pool.map(fetch,FILES))
    DOC.mkdir(parents=True,exist_ok=True)
    (DOC/'sources.json').write_text(json.dumps(dict(url=URL,files=files),indent=2)+'\n')
    print('Verified',len(files),'files')
