import igraph as ig
from collections import Counter
import json
from itertools import combinations
def key(D,y=None):
    G=ig.Graph(43,[(i+22,j) for i,b in enumerate(D) for j in b])
    colors=[1 if j==y else 0 for j in range(22)]+[2]*21
    order=G.canonical_permutation(color=colors);perm=[order.index(v) for v in range(43)]
    return (tuple(sorted(tuple(sorted(perm[j] for j in b)) for b in D)),perm[y] if y!=None else -1)
def root(D,y):
    petal=[sorted(set(b)-{y}) for b in D if y in b]
    assert len(petal)==5
    leaves=sum(petal,[])
    z,=set(range(22))-set(leaves)-{y}
    ren={v:i for i,v in enumerate(leaves+[z])}
    arms=[sorted(ren[i] for i in b) for b in D if y not in b]
    assert all(len(set(i//4 for i in b))==5 for b in arms)
    return arms
if __name__=='__main__':
    D=json.load(open('raw-links.json'))
    L={key(B):B for B in D}
    R=[]
    for i,B in enumerate(L.values()):
        G=ig.Graph(43,[(i+22,j) for i,b in enumerate(B) for j in b])
        deg=G.degree()[:22]
        labels=[y for y in range(22) if deg[y]==5]
        P={key(B,y):y for y in labels}
        print(i,sorted(d for d in deg if d<5),G.count_automorphisms(color=[0]*22+[1]*21),len(P),end=' ')
        for y in P.values():
            A=root(B,y)
            print((len(R),sum(20 in b for b in A),G.count_automorphisms(color=[1 if j==y else 0 for j in range(22)]+[2]*21)),end=' ')
            R.append(A)
        print()
    json.dump(list(L.values()),open('links.json','w'))
    json.dump(R,open('arms.json','w'))
    with open('arms.txt','w') as f:
        for A in R:print(*(sum(1<<j for j in b) for b in A),file=f)

