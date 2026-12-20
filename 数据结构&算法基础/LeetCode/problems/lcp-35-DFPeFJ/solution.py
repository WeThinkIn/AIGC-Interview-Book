from heapq import heappop, heappush


class Solution:
    def electricCarPlan(self, paths, cnt, start, end, charge):
        graph = [[] for _ in charge]
        for a, b, dist in paths:
            graph[a].append((b, dist))
            graph[b].append((a, dist))
        best = [[float("inf")] * (cnt + 1) for _ in charge]
        best[start][0] = 0
        heap = [(0, start, 0)]
        while heap:
            time, city, fuel = heappop(heap)
            if time != best[city][fuel]:
                continue
            if city == end:
                return time
            extra = time + charge[city]
            if fuel < cnt and extra < best[city][fuel + 1]:
                best[city][fuel + 1] = extra
                heappush(heap, (extra, city, fuel + 1))
            for other, dist in graph[city]:
                remaining = fuel - dist
                if remaining >= 0 and time + dist < best[other][remaining]:
                    best[other][remaining] = time + dist
                    heappush(heap, (time + dist, other, remaining))
        return -1
