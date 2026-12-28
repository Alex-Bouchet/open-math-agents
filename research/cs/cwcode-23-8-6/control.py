"""Calibration for the 23-point triple-packing checker. Standard Witt design W22."""
from itertools import product, combinations
from collections import Counter
from pathlib import Path
import math
# PG(2,4): x^2=x+1, in the basis (1,x).
def mul(a,b):
    v=(a if b&1 else 0) ^ (a<<1 if b&2 else 0)
    return v ^ (7 if v&4 else 0)
def dot(a,b): return mul(a[0],b[0]) ^ mul(a[1],b[1]) ^ mul(a[2],b[2])
P = [x for x in product(range(4),repeat=3) if next((a for a in x if a),0)==1]
L = [sum(1<<j for j,y in enumerate(P) if not dot(x,y)) for x in P]
assert len(P)==len(set(L))==21 and all(m.bit_count()==5 for m in L)
assert all((m&n).bit_count()==1 for m,n in combinations(L,2))
def subsets(k,n=21):
    return [sum(1<<i for i in t) for t in combinations(range(n),k)]
H = [h for h in subsets(6) if all((h&l).bit_count()<=2 for l in L)]
assert len(H)==168
C = [h for h in H if (h&H[0]).bit_count()%2==0]
assert len(C)==56
W = [l|(1<<21) for l in L]+C
assert len(W)==len(set(W))==77
def points(m):return [i for i in range(23) if (m>>i)&1]
def inspect(B):
    multiplicity=Counter(t for b in B for t in combinations(points(b),3))
    hist=Counter((b&c).bit_count() for b,c in combinations(B,2))
    print(len(B),'blocks,',len(multiplicity),'distinct triples, max multiplicity',max(multiplicity.values()),'intersections',hist)
    return multiplicity
def save(name,B):
    Path(name).write_bytes(''.join(f'{b:023b}\n' for b in B).encode('ascii'))
if __name__=='__main__':
    triple=inspect(W)
    assert len(triple)==math.comb(22,3) and set(triple.values())=={1}
    save('calibration-77.txt',W)
    save('boundary-bad.txt',[(1<<6)-1,7|(7<<6)])
    save('boundary-good.txt',[(1<<6)-1,3|(15<<6)])
