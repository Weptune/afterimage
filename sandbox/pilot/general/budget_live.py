"""Execute only the selected menus. Physics workers never load neural weights."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import json
import multiprocessing
import subprocess
from queue import SimpleQueue
from protocol import HERE
from adaptive_budget import calibrations,decide
from objectives import costs

def motor_paths(model,q,v,seconds,plans):
    from motors import run,mj
    d=mj.MjData(model)
    return [run(model,d,q,v,plan,seconds,False) for plan in plans]

def native_paths(proc,request,plans):
    line=json.dumps(dict(request,plans=plans),allow_nan=False,separators=(',',':'))
    proc.stdin.write(line+'\n')
    proc.stdin.flush()
    result=proc.stdout.readline()
    if not result:raise RuntimeError('Rapier worker exited')
    return json.loads(result)

class Rollouts:
    """Persistent CPU workers for independent alternatives. One CUDA model stays in the parent."""
    def __init__(self,engine,name,workers=3):
        self.engine=engine
        self.name=name
        self.workers=workers
        self.children=[]
        if name=='rapier':
            self.pool=ThreadPoolExecutor(max_workers=workers)
            for _ in range(workers-1):
                self.children.append(subprocess.Popen(['node','baseline_solver.mjs'],cwd=HERE,text=True,
                                                       stdin=subprocess.PIPE,stdout=subprocess.PIPE))
            self.available=SimpleQueue()
            for proc in [engine.proc,*self.children]:self.available.put(proc)
        elif name=='mujoco':
            self.pool=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'))
        else:raise ValueError('Unknown engine')

    def close(self):
        self.pool.shutdown(wait=True)
        for child in self.children:
            child.stdin.close()
            assert child.wait(timeout=15)==0

    def _demo_worker(self,request,plans):
        proc=self.available.get()
        try:return native_paths(proc,request,plans)
        finally:self.available.put(proc)

    def submit_demo(self,program):
        e=self.engine
        if self.name=='rapier':
            request=dict(world=e.world,seconds=e.seconds,correction=program)
            return self.pool.submit(self._demo_worker,request,e.plans)
        from motor_adapter import scaled
        return self.pool.submit(motor_paths,scaled(e.base,e.ids,program),e.q,e.v,e.seconds,e.plans)

    def batch(self,plans,program):
        e=self.engine
        if len(plans)%self.workers:raise ValueError('Expected evenly sized candidate batches')
        if self.name=='rapier':
            # Every worker reconstructs the identical reset independently.
            task=[partial(native_paths,proc,dict(world=e.world,correction=program,seconds=e.seconds))
                  for proc in [e.proc,*self.children]]
        else:
            from motor_adapter import scaled
            model=e.base if program is None else scaled(e.base,e.ids,program)
            task=[partial(motor_paths,model,e.q,e.v,e.seconds)]*self.workers
        jobs=[self.pool.submit(fn,plans[i::self.workers]) for i,fn in enumerate(task)]
        return [p for chunk in zip(*(job.result() for job in jobs),strict=True) for p in chunk]

def live(engine,name,world,row,policy,workers=None,overlap=False):
    """No archive or private costs. All objectives share a second menu if anyone needs it."""
    from baselines import calibrate
    programs,losses,replays,_=calibrate(engine,world,row,workers=workers if overlap else None)
    packet=row['packet']
    moving=[i for i,b in enumerate(world['bodies']) if b['dynamic']]
    pair=calibrations(losses,replays)
    roll=engine.roll if workers is None else workers.batch
    def forecast(m):
        paths=roll(packet['candidates'],programs[m])
        return -costs(dict(engine=name),dict(tests=paths,demos=packet['observations'],seconds=packet['seconds']),
                      packet['goals'],moving)
    first=forecast(pair.first)
    scores,mask=decide(pair,first,lambda:forecast(pair.second),policy)
    return scores,int(mask.any())
