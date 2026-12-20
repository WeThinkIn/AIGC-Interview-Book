"""Independent public-example and differential checks for nine catalog gaps."""
import itertools
import json
import math
import random
import runpy
import sys
import unittest
from collections import deque
from copy import deepcopy
from pathlib import Path
from local_batch import Batch

BATCH = Batch("additional")
RESULT = {n: {"generated": 0} for n in BATCH.sources}
CASES = {n: (fn, [{"args":a,"expected":w} for a,w in zip(BATCH.inputs[n], BATCH.official[n],strict=True)])
         for n,fn in BATCH.sources.items()}


def check(t,n,args,target):
    fn=CASES[n][0]
    t.assertEqual(fn(*deepcopy(args)),target,(n,str(args)[:160]))
    RESULT[n]["generated"]+=1


def subsequences(a):
    return (p for k in range(1,len(a)+1) for p in itertools.combinations(a,k))


def isprime(x):
    return x>1 and all(x%d for d in range(2,math.isqrt(x)+1))


class AdditionalTests(unittest.TestCase):
    def test_public(self):
        self.assertEqual(set(CASES),{4133,4134,4135,4136,4137,4139,4140,4141,4142})
        for n,(fn,cases) in CASES.items():
            for case in cases:
                self.assertEqual(fn(*deepcopy(case["args"])),case["expected"],n)

    def test_mirror(self):
        rng=random.Random(4133)
        for _ in range(500):
            a=[rng.randint(-5,5) for _ in range(rng.randrange(1,11))]
            best=1
            for seq in subsequences(a):
                half=len(seq)//2
                if half and sum(seq[:half])==sum(seq[-half:]):
                    best=max(best,len(seq))
            check(self,4133,[a],best)
        check(self,4133,[[20,-20]*25],49)
        check(self,4133,[[0]*50],50)

    def test_simulate(self):
        rng=random.Random(4134)
        for _ in range(300):
            a=[rng.randint(1,6) for _ in range(rng.randrange(2,14))]
            k=rng.randint(1,20)
            prev=a
            for _ in range(k):
                current=prev.copy()
                for i in range(len(a)-1):
                    current[i]-=int(prev[i]<=prev[i+1])
                    current[i+1]+=int(prev[i]<prev[i+1])
                prev=current
            check(self,4134,[a,k],prev)

    def test_grid(self):
        rng=random.Random(4135)
        for _ in range(400):
            h,w=rng.randint(1,7),rng.randint(1,7)
            grid=[[0]*w for _ in range(h)]
            edges=[[] for _ in range(h*w+1)]
            def connect(a,b):
                edges[a].append(b)
                edges[b].append(a)
            for i in range(h):
                for j in range(w):
                    cell=i*w+j
                    if i+1<h and rng.randrange(2):
                        grid[i][j]|=4
                        grid[i+1][j]|=1
                        connect(cell,cell+w)
                    if j+1<w and rng.randrange(2):
                        grid[i][j]|=2
                        grid[i][j+1]|=8
                        connect(cell,cell+1)
                    for boundary,bit in ((not i,1),(not j,8),(i==h-1,4),(j==w-1,2)):
                        if boundary and rng.random()<.25:
                            grid[i][j]|=bit
                            connect(cell,h*w)
            distance={h*w:0}
            frontier=[h*w]
            for curr in frontier:
                for nxt in edges[curr]:
                    if nxt not in distance:
                        distance[nxt]=distance[curr]+1
                        frontier.append(nxt)
            end=rng.randrange(h*w)
            check(self,4135,[grid,list(divmod(end,w))],distance.get(end,-1))

    def test_merges(self):
        rng=random.Random(4136)
        for _ in range(300):
            a=tuple(rng.randint(1,4) for _ in range(rng.randrange(1,11)))
            dist={a:0}
            queue=[a]
            for state in queue:
                if state==state[::-1]:
                    break
                for x,y in itertools.permutations(set(state),2):
                    child=tuple(y if v==x else v for v in state)
                    if child not in dist:
                        dist[child]=dist[state]+1
                        queue.append(child)
            check(self,4136,[list(a)],dist[state])

    def test_permutations(self):
        rng=random.Random(4137)
        for _ in range(65):
            n=rng.randint(1,5)
            goal=tuple(range(n))
            moves=rng.sample(range(1,n+1),rng.randrange(1,n+1))
            costs=[rng.randint(1,9) for _ in moves]
            # Bellman-Ford relaxation on every permutation, independent of heap order.
            dist={goal:0}
            states=list(itertools.permutations(goal))
            for _ in range(len(states)):
                old=dist.copy()
                for state in states:
                    if state not in old:
                        continue
                    for m,c in zip(moves,costs):
                        child=tuple(reversed(state[:m]))+state[m:]
                        dist[child]=min(dist.get(child,10**10),old[state]+c)
                if dist==old:
                    break
            for state in rng.sample(states,min(6,len(states))):
                check(self,4137,[list(state),moves,costs],dist.get(state,-1))

    def test_differences(self):
        rng=random.Random(4141)
        for _ in range(210):
            a=[rng.randint(1,100) for _ in range(rng.randint(2,11))]
            for id,values in ((4139,list(range(len(a)))),(4141,a)):
                best=max(len(seq) for seq in subsequences(values) if all(isprime(abs(u-v)) for u,v in zip(seq,seq[1:])))
                check(self,id,[a],best)
        check(self,4141,[[1,10000000,3]],2)
        check(self,4141,[[1,3]*500],1000)

    def test_digits(self):
        rng=random.Random(4140)
        for _ in range(280):
            a=[rng.randrange(1,10**9+1) for _ in range(rng.randint(1,36))]
            d=rng.randint(1,len(a))
            sums=[sum(map(int,str(x))) for x in a]
            count=sum(x==y and j-i>=d for (i,x),(j,y) in itertools.combinations(enumerate(sums),2))
            check(self,4140,[a,d],count)
        check(self,4140,[[999999999]*100000,1],4999950000)
        check(self,4140,[[10**9,1],1],1)

    def test_queries(self):
        rng=random.Random(4142)
        queries=["".join(x) for x in itertools.combinations_with_replacement("abcde",2)]
        for _ in range(320):
            s="".join(rng.choices("abcde",k=rng.randrange(2,27)))
            ans=[]
            for lo,hi in queries:
                def count(part):
                    return len({c for c in part if lo<=c<=hi})
                ans.append(next((i for i in range(len(s)-1) if count(s[:i+1])==count(s[i+1:])), -1))
            check(self,4142,[s,queries],ans)


if __name__=="__main__":
    unittest.main(verbosity=2)
