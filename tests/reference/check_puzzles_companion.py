"""Exact, standalone design checks. No model, repository, rendered episode or data split."""
from itertools import permutations, combinations, product
from collections import Counter
from fractions import Fraction as F

B = range(4)
P = list(permutations(B))
def parity(p):
    return sum(p[i] > p[j] for i,j in combinations(B,2)) % 2

def dist(rows, indices):
    return {k:F(v,len(rows)) for k,v in Counter(tuple(p[i] for i in indices) for p in rows).items()}

def success(rows, f, photos):
    groups = {}
    for p in rows:
        groups.setdefault(tuple(p[j] for j in photos),Counter())[p[f]] += 1
    return F(sum(max(c.values()) for c in groups.values()),len(rows))

def passive():
    orders = [p for p in P if p[0]==0]
    held = Counter()
    easy = decisive = diff = same = 0
    for f,j,k in product(B,repeat=3):
        targets = []
        for p in orders:
            rows = [p[s:]+p[:s] for s in B]
            assert all(set(dist(rows,[i]).values()) == {F(1,4)} for i in B)
            t, = [x[f] for x in rows if x[j]==k]
            targets.append(t)
        if f==j:
            assert targets == [k]*6
            easy += 6
        else:
            decisive += 6
            held[tuple(sorted((f,j)))] += 6
            assert Counter(targets)==Counter({i:2 for i in B if i!=k})
            for a,b in combinations(targets,2):
                diff += a!=b
                same += a==b
    assert (easy,decisive,diff,same)==(96,288,576,144)
    assert len(held)==6 and set(held.values())=={48}
    print('Passive: 384 cases, 48 decisive sextets, 12 change + 3 preserve per sextet, 48 held cases per fold.')

def two_photos():
    even,odd = [[p for p in P if parity(p)==b] for b in [0,1]]
    assert len(even)==len(odd)==12
    for n in [1,2]:
        for indices in permutations(B,n):
            assert dist(even,indices)==dist(odd,indices)
    for f,j,l in permutations(B,3):
        for rows in [even,odd,P]:
            assert success(rows,f,[])==F(1,4)
            assert success(rows,f,[j])==F(1,3)
            assert success(rows,f,[j,l])==(F(1,2) if rows==P else 1)
        for k,m in permutations(B,2):
            a,b = [p[f] for p in P if p[j]==k and p[l]==m]
            assert a!=b
    print('Parity: equal all singleton and pair tables. 0/1/2 photos with history = 1/4, 1/3, 1. Without = 1/4, 1/3, 1/2.')

def active():
    # Arrange ABCD cyclically, random reflection and rotation, then reroute to bays.
    wheel = [tuple((r+s*i)%4 for i in B) for r,s in product(B,[1,-1])]
    c=F(1,10)
    values=[]
    for routing in [(0,2,1,3),(0,1,2,3)]:
        rows = [tuple(p[i] for i in routing) for p in wheel]
        assert len(set(rows))==8
        assert all(dist(rows,[i])==dist(P,[i]) for i in B)
        values.append([success(rows,0,[]),success(rows,0,[1])-c,success(rows,0,[2])-c])
    assert values == [[F(1,4),F(9,10),F(2,5)],[F(1,4),F(2,5),F(9,10)]]
    fixed=max(sum(x)/2 for x in zip(*values))
    adaptive=sum(map(max,values))/2
    assert adaptive-fixed==F(1,4)
    print('Active: direct 1/4. Best fixed inspection 13/20 with history at repair. Adaptive 9/10. Gain 1/4.')

def noisy():
    # Equal class priors. Two independent binary channels conditional on the true parity.
    for r,expected in [(F(3,5),F(1,3)),(F(9,10),F(3,4))]:
        joint = {(h,a,b): F(1,2)*(r if a==h else 1-r)*(F(3,4) if b==h else F(1,4))
                 for h,a,b in product(range(2),repeat=3)}
        assert sum(joint.values())==1
        post = joint[1,1,0]/(joint[1,1,0]+joint[0,1,0])
        assert post==expected
        print('Noisy parity: early',r,'late contradictory cue gives',post)

if __name__=='__main__':
    passive()
    two_photos()
    active()
    noisy()
