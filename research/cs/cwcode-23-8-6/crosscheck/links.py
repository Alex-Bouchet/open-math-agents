"""Dual point-link enumeration on a 22-set with 21 quintuples."""
from itertools import permutations, combinations, product
from collections import Counter,defaultdict
from functools import lru_cache
import time, json
def agree(a,b):
    return sum(x==y and x>=0 for x,y in zip(a,b))
def cliques(cands,lo,hi):
    # Every pair agrees at most once. A full point of the link can miss only one other point.
    n=len(cands)
    masks=[sum(1<<j for j,y in enumerate(cands) if agree(x,y)==1) for x in cands]
    dis=[sum(1<<j for j,y in enumerate(cands) if agree(x,y)==0) for x in cands]
    def visit(C,D,S):
        if len(S)>=lo:
            yield S
            if len(S)==hi:return
        while C.bit_count()+len(S)>=lo and C:
            bit=C&-C
            i=bit.bit_length()-1
            C^=bit
            if not (D&bit):
                # If i has no required mate we can ban all future mates of i, or pick one now.
                yield from visit(C&masks[i],D,S+(i,))
                p=C&dis[i]
                while p:
                    b=p&-p
                    p^=b
                    j=b.bit_length()-1
                    if len(S)+2<=hi:
                        yield from visit(C&masks[i]&masks[j],D,S+(i,j))
    # avoid duplicate order by always taking the least unused member with its unique mate (if any)
    for indices in visit((1<<n)-1,0,()):
        yield tuple(cands[i] for i in indices)
def firstcase():
    A=[p for p in permutations(range(5)) if all(x!=i for i,x in enumerate(p))]
    return list(cliques(A,12,12))
def secondcase():
    # 4 full points labeled (0,i,i,i,i). Others have distinct entries in columns 1:.
    A=[(c,)+p for c in [1,2,3] for p in permutations(range(4))]
    # Fix one member to (1,0,1,2,3) by color and column normalizations.
    first=A[0]
    for C in cliques([x for x in A if agree(x,first)<=1],7,11):
        # Restriction to one missing mate, counting first as well.
        d=[x for x in C if agree(x,first)==0]
        if len(d)>1:continue
        if d and any(x!=d[0] and agree(x,d[0])==0 for x in C):continue
        yield (first,)+C
if __name__=='__main__':
    print("first",len(firstcase()))
    S=list(secondcase())
    print("second",len(S),Counter((len(C),sum(agree(x,y)==0 for x,y in combinations(C,2))) for C in S))
    json.dump(S,open('raw.json','w'))
