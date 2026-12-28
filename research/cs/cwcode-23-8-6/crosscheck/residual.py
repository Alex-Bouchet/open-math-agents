from itertools import combinations
from collections import Counter
import json,time,sys
def bits(x):
    while x:
        b=x&-x
        yield b.bit_length()-1
        x^=b
def masks(n,k):
    return [sum(1<<j for j in c) for c in combinations(range(n),k)]
allblocks=masks(21,6)
def prepare():
    bypoint=[bytearray((len(allblocks)+7)//8) for j in range(21)]
    for i,b in enumerate(allblocks):
        for j in bits(b):
            bypoint[j][i>>3]|=1<<(i&7)
    return [int.from_bytes(row,'little') for row in bypoint]
P=prepare()
def forbidden(b):
    one=two=three=0
    for j in bits(b & ((1<<21)-1)):
        three|=two&P[j]
        two|=one&P[j]
        one|=P[j]
    return three
def candidates(F):
    left=(1<<len(allblocks))-1
    for b in F:left&=~forbidden(b)
    return [allblocks[i] for i in bits(left)]
def solve(V,goal=41):
    n=len(V)
    adj=[sum(1<<j for j,c in enumerate(V) if (b&c).bit_count()<=2) for b in V]
    nodes=0
    def branch(live,need):
        nonlocal nodes
        nodes+=1
        if need==0: return []
        if live.bit_count()<need:return None
        color=0
        order=[]
        while live:
            color+=1
            allow=live
            while allow:
                # Pick the first available vertex. Any proper coloring suffices as a certificate.
                v=(allow&-allow).bit_length()-1
                live^=1<<v
                allow&=~adj[v]
                allow&=live
                order.append((color,v))
        if color<need:return None
        for color,v in order:live|=1<<v
        for color,v in reversed(order):
            if color<need:break
            live^=1<<v
            ans=branch(live&adj[v],need-1)
            if ans!=None:return [V[v]]+ans
        return None
    sol=branch((1<<n)-1,goal)
    return sol,nodes
if __name__=='__main__':
    hist=Counter()
    for r,line in enumerate(open("representatives.txt")):
        i,j,*F=map(int,line.split())
        V=candidates(F)
        assert all((b&c).bit_count()<=2 for b in V for c in F)
        if r==0:
            control,n=solve([v for v in V if v<1<<20],40)
            assert control is not None
            print('control',len(F+control),n,flush=True)
            json.dump(F+control,open('rescontrol.json','w'))
        listV=V[:]; V.sort(key=lambda b:sum((b&c).bit_count()<=2 for c in listV),reverse=True)
        ans,n=solve(V)
        hist[len(V),n]+=1
        if ans!=None:
            print("FOUND",r,len(ans));json.dump(F+ans,open('candidate.json','w'));break
        print(r,i,j,len(V),n,flush=True)
    print('nodes',sum(n*t for (s,n),t in hist.items()),'cases',sum(hist.values()))

