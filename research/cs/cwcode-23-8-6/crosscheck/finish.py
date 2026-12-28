from links import *
def roots():
    R=json.load(open('raw.json'))
    M=[set(tuple(c) for c in r) for r in R if len(r)==12]
    assert len(M)==2
    assert all(sum(set(tuple(c) for c in r)<=m for m in M)==1 for r in R)
    assert len({tuple(sorted(tuple(x) for x in r)) for r in R})==len(R)
    # interchange symbols 2 and 3 of column 0 to switch the two OA completions
    assert {(c if c==1 else 5-c,a,b,d,e) for c,a,b,d,e in M[0]}==M[1]
    full=sorted(M[0])+[(0,i,i,i,i) for i in range(4)]
    assert all(agree(x,y)==1 for x,y in combinations(full,2))
    return full
def fill(full,holes):
    # k-1 missing rows. Each of five columns must lose exactly 1 value.
    # Split the available seats into k partial rows of sizes 0..4 with one blank per column across these partial rows.
    k=1+len(holes)
    rest=[x for i,x in enumerate(full) if i not in holes]
    omit=[full[i] for i in holes]
    domain=[[-1]+sorted({x[j] for x in omit}) for j in range(5)]
    cand=defaultdict(list)
    for p in product(*domain):
        miss=sum(1<<j for j,x in enumerate(p) if x<0)
        if miss and miss.bit_count()<=6-k and all(agree(x,p)<=1 for x in rest):
            cand[miss].append(p)
    def visit(unused,S):
        if not unused:
            if len(S)==k:yield tuple(S)
            return
        if len(S)>=k:return
        m=unused
        while m:
            if m & (unused&-unused) and (unused^m).bit_count()>=k-len(S)-1:
                for p in cand[m]:
                    if all(agree(x,p)<=1 for x in S) and all(t<0 or sum(x[j]==t for x in S)+sum(x[j]==t for x in rest)<4 for j,t in enumerate(p)):
                        yield from visit(unused^m,S+[p])
            m=(m-1)&unused
    for part in visit(31,[]):
        D=[list(range(5))]+[[j]+[5+i for i,r in enumerate(rest+list(part)) if r[j]==c]
                       for j in range(5) for c in range(4)]
        if any(len(b)!=5 for b in D): continue
        assert all(len(set(b)&set(c))<=1 for b,c in combinations(D,2))
        yield D,part,omit
if __name__=='__main__':
    full=roots()
    totals=Counter()
    examples=[]
    for k in range(1,6):
        for holes in combinations(range(1,12),k-1):
            for D,P,O in fill(full,holes):
                exotic=sum(not any(agree(p,o)==sum(i>=0 for i in p) for o in O) for p in P)
                key=(k,tuple(sorted(p.count(-1) for p in P)),exotic)
                totals[key]+=1
                examples.append(D)
        print(k,len(examples),totals,flush=True)
    json.dump(examples,open('raw-links.json','w'))



