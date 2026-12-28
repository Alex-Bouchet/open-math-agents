from canon import *
arms=[[sum(1<<j for j in block) for block in arm] for arm in json.load(open('arms.json'))]
def fixed(i,T):
    return [v+(1<<21) for v in arms[i]]+[v+(1<<22) for v in T]+[(15<<(4*k))+(3<<21) for k in range(5)]
def rep(F):
    G=ig.Graph(60,[(i+23,j) for i,b in enumerate(F) for j in range(23) if b>>j&1])
    order=G.canonical_permutation(color=[0]*21+[1]*2+[2]*37)
    perm=[1<<order.index(v) for v in range(23)]
    return tuple(sorted(sum(perm[j] for j in range(23) if b>>j&1) for b in F))
if __name__=='__main__':
    counts=Counter()
    pairs={}
    for line in open('pairs0.txt'):
        i,j,*T=map(int,line.split())
        F=fixed(i,T)
        key=rep(F)
        if key not in pairs:
            assert len(F)==37 and all(b.bit_count()==6 for b in F)
            assert all((b&c).bit_count()<=2 for b,c in combinations(F,2))
            pairs[key]=(i,j,F)
            counts[i,j]+=1
    print(len(pairs),counts)
    with open('representatives.txt','w') as f:
        for i,j,F in pairs.values(): print(i,j,*F,file=f)
