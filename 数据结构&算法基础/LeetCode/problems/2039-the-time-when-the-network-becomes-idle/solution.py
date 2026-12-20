from collections import deque


class Solution:
    def networkBecomesIdle(self, edges, patience):
        n = len(patience)
        adj = [[] for _ in patience]
        for x, y in edges:
            adj[x].append(y)
            adj[y].append(x)
        dist = [-1] * n
        dist[0] = 0
        q = deque([0])
        last = 0
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] >= 0:
                    continue
                dist[v] = dist[u] + 1
                q.append(v)
                r = dist[v] * 2
                p = patience[v]
                last = max(last, (r - 1) // p * p + r)
        return last + 1
