from heapq import heapify, heappush, heappop


class Solution:
    def findCrossingTime(self, n, k, time):
        rank = [(-x - z, -i) for i, (x, _, z, _) in enumerate(time)]
        left = rank[:]
        heapify(left)
        right = []
        picking = []
        putting = []
        now = 0
        while n or right or picking:
            while picking and picking[0][0] <= now:
                _, i = heappop(picking)
                heappush(right, rank[i])
            while putting and putting[0][0] <= now:
                _, i = heappop(putting)
                heappush(left, rank[i])
            if right:
                i = -heappop(right)[1]
                now += time[i][2]
                heappush(putting, (now + time[i][3], i))
            elif n and left:
                i = -heappop(left)[1]
                now += time[i][0]
                n -= 1
                heappush(picking, (now + time[i][1], i))
            else:
                now = min(
                    picking[0][0] if picking else float("inf"),
                    putting[0][0] if n and putting else float("inf"),
                )
        return now
