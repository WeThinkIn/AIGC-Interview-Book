from heapq import heappush, heappop


class Solution:
    def getOrder(self, tasks):
        order = sorted((t, d, i) for i, (t, d) in enumerate(tasks))
        i = clock = 0
        ready = []
        ans = []
        while i < len(tasks) or ready:
            if not ready:
                clock = max(clock, order[i][0])
            while i < len(tasks) and order[i][0] <= clock:
                _, d, j = order[i]
                heappush(ready, (d, j))
                i += 1
            d, j = heappop(ready)
            ans.append(j)
            clock += d
        return ans
