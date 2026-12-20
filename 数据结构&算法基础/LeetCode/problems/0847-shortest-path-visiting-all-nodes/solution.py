from collections import deque


class Solution:
    def shortestPathLength(self, graph):
        n = len(graph)
        all_seen = (1 << n) - 1
        queue = deque((i, 1 << i, 0) for i in range(n))
        seen = [{1 << i} for i in range(n)]
        while queue:
            u, mask, dist = queue.popleft()
            if mask == all_seen:
                return dist
            for v in graph[u]:
                nxt = mask | (1 << v)
                if nxt not in seen[v]:
                    seen[v].add(nxt)
                    queue.append((v, nxt, dist + 1))
