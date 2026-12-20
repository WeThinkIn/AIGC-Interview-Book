from heapq import heappush, heappop


class Solution:
    def modifiedGraphEdges(self, n, edges, source, destination, target):
        graph = [[] for _ in range(n)]
        for i, (a, b, w) in enumerate(edges):
            graph[a].append((b, i))
            graph[b].append((a, i))

        def distances(start, lower=None):
            dist = [float("inf")] * n
            dist[start] = 0
            q = [(0, start)]
            while q:
                cost, u = heappop(q)
                if cost != dist[u]:
                    continue
                for v, i in graph[u]:
                    w = edges[i][2]
                    if w < 0:
                        if lower is None:
                            w = 1
                        else:
                            w = max(1, target - cost - lower[v])
                            edges[i][2] = w
                    if cost + w < dist[v]:
                        dist[v] = cost + w
                        heappush(q, (dist[v], v))
            return dist

        lower = distances(destination)
        if lower[source] > target:
            return []
        actual = distances(source, lower)
        return edges if actual[destination] == target else []
