"""Offline labels only. Validate the first 12 costs against the sealed original panel."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from subprocess import Popen,PIPE
import json
import numpy as np
from protocol import HERE,digest
from external_sources import ROOT
from external_run import load_panel,public,filehash
from future_menus import menu,evaluate,OUT


def simulate(proc,name,j,plans):
    proc.stdin.write(json.dumps(dict(id=name,j=j,plans=plans))+'\n')
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def main():
    OUT.mkdir(exist_ok=True)
    n=3
    with ExitStack() as stack:
        workers=[stack.enter_context(Popen(['node','future_truth.mjs'],cwd=HERE,text=True,
                       stdin=PIPE,stdout=PIPE)) for _ in range(n)]
        for w in workers:stack.callback(w.stdin.close)
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=n))
        for e in load_panel():
            if e['engine']!='rapier':continue
            name=e['id']
            dest=OUT/(name+'-truth.npz')
            private=ROOT/(name+'-private.json')
            assert filehash(private)==e['private'] and filehash(ROOT/(name+'-mesh.json'))==e['mesh']
            labels=json.loads(private.read_bytes())
            data={}
            for j,(row,label) in enumerate(zip(public(e),labels,strict=True)):
                plans=menu(row)
                jobs=[pool.submit(simulate,w,name,j,plans[i::n]) for i,w in enumerate(workers)]
                paths=[None]*len(plans)
                for i,job in enumerate(jobs):paths[i::n]=job.result()
                scores=evaluate(row['packet'],paths,[0,1])
                assert row['id']==label['id']
                np.testing.assert_array_equal(scores[:,:12],label['cost'])
                data.update({str(j)+k:v for k,v in dict(menu=digest(plans),id=row['id'],cost=scores).items()})
                print(name,j,flush=True)
            np.savez_compressed(dest,**data)


if __name__=='__main__':main()
