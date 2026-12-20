from heapq import heappop, heappush


class Solution:
    def findTheCity(self, n, edges, distanceThreshold):
        graph = [[] for _ in range(n)]
        for a, b, w in edges:
            if w <= distanceThreshold:
                graph[a].append((b, w))
                graph[b].append((a, w))
        best = n + 1
        ans = n - 1
        for start in range(n - 1, -1, -1):
            dist = [distanceThreshold + 1] * n
            dist[start] = 0
            q = [(0, start)]
            count = 0
            while q and count < best:
                cost, u = heappop(q)
                if cost != dist[u]:
                    continue
                count += 1
                for v, w in graph[u]:
                    nd = cost + w
                    if nd < dist[v]:
                        dist[v] = nd
                        heappush(q, (nd, v))
            if count < best:
                best, ans = count, start
        return ans
