"""Build and audit the proposed scaling matrix. Standard library only, no training."""
from collections import Counter
import csv
import itertools
import json
import random
from pathlib import Path

DOC = Path("docs/evidence/afterimage-wm-scaling")
WIDTHS = (32,96,224)
LARGE = (448,736)
VOLUMES = (768,3072,12288)
DIVERSITIES = (3,6,12)
SEEDS = (601,602,603)
PANELS = range(4)
STEPS, BATCH, ACTIONS = 4800,128,25
# Every column spans impulse response, continuous dynamics and impacts.
FAMILIES = (
    ("mass","axis_gain","saturating_impulse","rotated_impulse"),
    ("viscous","quadratic_drag","constant_wind","center_spring"),
    ("restitution","tangent_loss","speed_bounce","axis_bounce"),
)


def family(pair, diversity, panel, seed):
    """Same physical factor per pair and all 25 actions. Balanced per 12-layout block."""
    if diversity not in DIVERSITIES or panel not in PANELS or seed not in SEEDS:
        raise ValueError("Unknown roster")
    stride = 1+SEEDS.index(seed)
    offsets = [0,stride]+[i for i in (1,2,3) if i!=stride]
    slot = (pair//3)%(diversity//3)
    return FAMILIES[pair%3][(panel+offsets[slot])%4]


def roster(diversity,panel,seed):
    return sorted({family(i,diversity,panel,seed) for i in range(12)})


def draws(volume,seed):
    """Yield (pair ID, menu index) in a common order. Expand each to both twins.

    One shuffled pass over the largest bank folds down to balanced smaller
    banks. Each consecutive 19,200 draws covers the 768-pair bank once.
    """
    if volume not in VOLUMES or seed not in SEEDS:
        raise ValueError("Unknown bank or seed")
    rng = random.Random(8000+seed)
    base = VOLUMES[0]
    # Random per-item offsets prevent every early batch coming from one prefix.
    offsets = [rng.randrange(VOLUMES[-1]//base) for _ in range(base*ACTIONS)]
    for cycle in range(VOLUMES[-1]//base):
        ids = list(range(base*ACTIONS))
        rng.shuffle(ids)
        for item in ids:
            pair,action = divmod(item,ACTIONS)
            yield (pair+base*(offsets[item]+cycle))%volume,action


def parameters(width):
    # Input, positions, eight pre-norm blocks and normalized XY output.
    return (16+1+72)*width+8*(12*width**2+13*width)+2*width+8*width+8


def phase(width,volume,diversity,panel,seed):
    if width in LARGE:
        return "extension"
    corner = width in (32,224) and volume in (768,12288) and diversity in (3,12)
    if corner and panel==0 and seed==SEEDS[0]:
        return "pilot"
    return "corners" if corner else "interior"


def jobs():
    for width,volume,diversity,seed,panel in itertools.product(
            WIDTHS+LARGE,VOLUMES,DIVERSITIES,SEEDS,PANELS):
        if width in LARGE and (volume,diversity)!=(max(VOLUMES),max(DIVERSITIES)):
            continue
        yield dict(run=f"w{width}-n{volume}-d{diversity}-s{seed}-p{panel}",
                   phase=phase(width,volume,diversity,panel,seed),width=width,
                   parameters=parameters(width),pairs=volume,distinct_paths=volume*2*ACTIONS,
                   repeats=max(VOLUMES)//volume,families=diversity,seed=seed,panel=panel,
                   law_roster="|".join(roster(diversity,panel,seed)),steps=STEPS,
                   batch=BATCH,init_seed=seed,layout_seed=7000+seed,
                   schedule_seed=8000+seed)


def audit(rows):
    assert len({r["run"] for r in rows})==len(rows)
    assert all(r["distinct_paths"]*r["repeats"]==STEPS*BATCH for r in rows)
    core = [r for r in rows if r["width"] in WIDTHS]
    assert len(core)==len(WIDTHS)*len(VOLUMES)*len(DIVERSITIES)*len(SEEDS)*len(PANELS)
    factors = ("width","pairs","families")
    for stage in ("pilot","corners","interior"):
        include = ("pilot","corners","interior")[:1+("pilot","corners","interior").index(stage)]
        subset = [r for r in core if r["phase"] in include]
        levels = [sorted({r[k] for r in subset}) for k in factors]
        blocks = {(r["panel"],r["seed"]) for r in subset}
        cells = Counter(tuple(r[k] for k in factors) for r in subset)
        assert cells==Counter({k:len(blocks) for k in itertools.product(*levels)})
    for seed,panel in itertools.product(SEEDS,PANELS):
        small,medium,big = (set(roster(d,panel,seed)) for d in DIVERSITIES)
        assert small<medium<big
        for d in DIVERSITIES:
            counts = Counter()
            for i in range(max(VOLUMES)):
                counts[family(i,d,panel,seed)] += 1
                if i+1 in VOLUMES:
                    assert len(counts)==d and set(counts.values())=={(i+1)//d}
    for seed in SEEDS:
        counts = [bytearray(v*ACTIONS) for v in VOLUMES]
        for i,items in enumerate(zip(*(draws(v,seed) for v in VOLUMES),strict=True),1):
            for buf,(pair,shot),volume in zip(counts,items,VOLUMES):
                assert pair==items[-1][0]%volume and shot==items[-1][1]
                buf[pair*ACTIONS+shot] += 1
        assert i*2==BATCH*STEPS
        for volume,buf in zip(VOLUMES,counts):
            assert set(buf)=={max(VOLUMES)//volume}
    for d in DIVERSITIES:
        for seed in SEEDS:
            for i in range(12):
                # At every layout index, each mechanism occurs once across panels.
                assert {family(i,d,p,seed) for p in PANELS}==set(FAMILIES[i%3])
    for stratum in FAMILIES:
        pairs = Counter(tuple(sorted(set(roster(6,p,s))&set(stratum))) for s in SEEDS for p in PANELS)
        assert len(pairs)==6 and set(pairs.values())=={2}
    assert len(rows)-len(core)==len(LARGE)*len(PANELS)*len(SEEDS)


def budget(rows,profile):
    result = {}
    for w in WIDTHS+LARGE:
        hw = profile["widths"][str(w)]
        assert parameters(w)==hw["params"]
        n = hw["params"]
        fwd = hw["batches"]["128"]["median_ms"]*STEPS/1000
        result[w] = dict(params=n,forward_seconds=fwd,
            training_minutes_scenario=[fwd*k/60 for k in (3,6)],
            fp32_weights_mib=n*4/2**20,adam_persistent_mib=n*16/2**20,
            full_batch_residual_mib=128*72*w*8*2/2**20)
    sums = {}
    for stage in ("pilot","corners","interior","extension","core","all"):
        subset = [r for r in rows if r["phase"]==stage or stage=="all" or
                  (stage=="core" and r["phase"]!="extension")]
        seconds = sum(result[r["width"]]["forward_seconds"] for r in subset)
        sums[stage] = dict(runs=len(subset),samples=len(subset)*STEPS*BATCH,
            fp32_weights_gib=sum(r["parameters"]*4 for r in subset)/2**30,
            local_training_hours_scenario=[seconds*k/3600 for k in (3,6)])
    return dict(widths=result,stages=sums)


def build():
    rows = list(jobs())
    audit(rows)
    profile = json.loads((DOC/"local-forward.json").read_text())
    totals = budget(rows,profile)
    with (DOC/"matrix.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:("pilot","corners","interior","extension").index(r["phase"])))
    (DOC/"budget.json").write_text(json.dumps(totals,indent=2)+"\n")
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    build()
