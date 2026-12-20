class Solution:
    def magnificentSets(self, n, edges):
        adj = [[] for _ in range(n)]
        for a, b in edges:
            adj[a - 1].append(b - 1)
            adj[b - 1].append(a - 1)
        color = [0] * n
        ans = 0
        for start in range(n):
            if color[start]:
                continue
            color[start] = 1
            comp = [start]
            for u in comp:
                for v in adj[u]:
                    if color[u] == color[v]:
                        return -1
                    if not color[v]:
                        color[v] = -color[u]
                        comp.append(v)
            width = 1
            for s in comp:
                dist = [0] * n
                dist[s] = 1
                queue = [s]
                for u in queue:
                    for v in adj[u]:
                        if not dist[v]:
                            dist[v] = dist[u] + 1
                            queue.append(v)
                width = max(width, dist[queue[-1]])
            ans += width
        return ans
