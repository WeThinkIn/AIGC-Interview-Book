from heapq import heappush, heappop


class Solution:
    def eatenApples(self, apples, days):
        q = []
        eaten = 0
        for i, (count, life) in enumerate(zip(apples, days)):
            if count:
                heappush(q, [i + life, count])
            while q and q[0][0] <= i:
                heappop(q)
            if q:
                eaten += 1
                q[0][1] -= 1
                if not q[0][1]:
                    heappop(q)
        day = len(apples)
        while q:
            expires, count = heappop(q)
            if expires > day:
                take = min(count, expires - day)
                day += take
                eaten += take
        return eaten
