"""Check checkpoint lineage and assess ranking on fixed, already labelled launch sets."""
from collections import Counter
from dataclasses import replace
from statistics import mean
import json

import torch

from dataset import ENGINES, SEEDS, OUT, ROOT, CACHE, read, provenance, records, example
from runner import load_arm, ARMS, ProposalEngine, digest
from afterimage_wm.gen2.planning import generate, shortlist


def verify_fits(device):
    report=read(OUT/'training.json')
    config=report['config']
    assert len(report['runs'])==len(SEEDS)*len(ARMS)
    initial=ProposalEngine(device=device)
    init=digest(initial.net.state_dict())
    models={'initial':initial}
    seen={init}
    for source in ARMS:
        for seed in SEEDS:
            name=f'{source}-{seed}'
            engine=load_arm(source,seed,device)
            state=digest(engine.net.state_dict())
            meta=read(ROOT/'artifacts/cross-engine'/f'{name}.json')
            line=provenance(source,seed)
            run,=[r for r in report['runs'] if r['lineage']==line]
            assert state==run['weights'] and state not in seen
            assert init==line['initial']
            assert run['steps']==config['epochs']*384//config['batch']
            assert len(run['history'])==config['epochs']
            assert [v['epoch'] for v in run['validation']]==config['validate']
            assert all(v['requests']==48 for v in run['validation'])
            chosen=min(run['validation'],key=lambda v:(-v['solved'],v['loss'],v['epoch']))
            assert chosen['epoch']==run['selected']==meta['selected']
            assert chosen['weights']==state
            train=records(source,'train',seed)
            assert run['allocation']==Counter(r['source'] for r in train)
            assert run['positives']==sum(t['pass'] for r in train for t in r['labels'])
            seen.add(state)
            models[name]=engine
    assert len(seen)==10
    archive=CACHE/'evaluation.json'
    if archive.exists():
        with archive.open() as f:
            # Read the leading metadata without allocating the entire action log.
            header=json.loads(f.read(4096).split(',"rows":')[0]+'}')
        assert header['status']['weights']=={k:digest(v.net.state_dict()) for k,v in models.items()}
    return models


@torch.inference_mode()
def rank_validation(models,device):
    # Post-selection diagnostic. Scoring the same 32 recorded actions isolates
    # ranking from generation. It cannot establish held-out planning success.
    output={}
    for engine in ENGINES:
        examples=[example(row,device) for row in records(engine,'validation',SEEDS[0])]
        reference=[int(passed.any()) for _,(_,_,passed) in examples]
        output[engine]={'available':sum(reference),'models':{}}
        for name,model in models.items():
            counts=Counter()
            for p,(actions,_,passed) in examples:
                forecast,score=model.net.predict(p.world,model.net.context(p.world),actions)
                assert torch.isfinite(forecast).all() and torch.isfinite(score).all()
                order=score.argsort(descending=True,stable=True)
                for k in (1,4,16):
                    counts[f'top{k}']+=int(passed[order[:k]].any())
            output[engine]['models'][name]=dict(counts)
    return output


@torch.inference_mode()
def swap_validation(models,device):
    """Change the score on the exact same 4096 candidates. No test scenes."""
    rows=[]
    for engine in ENGINES:
        source,=[e for e in ENGINES if e!=engine]
        for row in records(engine,'validation',SEEDS[0]):
            p,_=example(row,device)
            w=p.world
            for seed in SEEDS:
                initial=models['initial'].net
                fitted=models[f'{source}-{seed}'].net
                variants={}
                for generator,own,other in [('initial',initial,fitted),('trained',fitted,initial)]:
                    bank=generate(own,p,4096,seed)
                    forecast,score=other.predict(w,other.context(w),bank.coefficients)
                    alternate=replace(bank,forecast=forecast,score=score)
                    for name,b in [(generator+'-both',bank),(generator+'-swapped',alternate)]:
                        ids,commands=shortlist(b)
                        assert len(ids)==16
                        variants[name]=dict(version=1,verified=False,generated=4096,probes=p.probes,
                                            ids=ids.tolist(),commands=commands[:,:1].tolist())
                rows.append(dict(source=source,engine=engine,key=row['key'],seed=seed,variants=variants))
    (CACHE/'validation-swap.json').write_text(json.dumps(rows,allow_nan=False))


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    models=verify_fits(device)
    ranking=rank_validation(models,device)
    print('Verified all nine selected checkpoints.')
    for target,result in ranking.items():
        print(target,'solvable',result['available'])
        for source in ['initial',*ARMS]:
            rows=[x for n,x in result['models'].items() if n.split('-')[0]==source]
            print(source,*[round(mean(r[k] for r in rows),1) for k in ('top1','top4','top16')])
    (OUT/'ranking.json').write_text(json.dumps(ranking,indent=2)+'\n')
    swap_validation(models,device)


if __name__=='__main__':
    main()
