from heapq import heapify, heappush, heappop


class Solution:
    def assignTasks(self, servers, tasks):
        free = [(w, i) for i, w in enumerate(servers)]
        heapify(free)
        busy = []
        now = 0
        out = []
        for t, d in enumerate(tasks):
            now = max(t, now)
            if not free:
                now = max(now, busy[0][0])
            while busy and busy[0][0] <= now:
                _, w, i = heappop(busy)
                heappush(free, (w, i))
            w, i = heappop(free)
            out.append(i)
            heappush(busy, (now + d, w, i))
        return out
