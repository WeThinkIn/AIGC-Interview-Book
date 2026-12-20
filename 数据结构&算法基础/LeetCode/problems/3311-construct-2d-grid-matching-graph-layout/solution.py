class Solution:
    def constructGridLayout(self, n, edges):
        graph = [[] for _ in range(n)]
        for a, b in edges:
            graph[a].append(b)
            graph[b].append(a)

        def distances(src):
            dist = [-1] * n
            dist[src] = 0
            queue = [src]
            for u in queue:
                for v in graph[u]:
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1
                        queue.append(v)
            return dist

        start = min(range(n), key=lambda i: len(graph[i]))
        d = distances(start)
        if len(graph[start]) == 1:
            row = [None] * n
            for i, t in enumerate(d):
                row[t] = i
            return [row]
        other = min(
            (i for i in range(n) if i != start and len(graph[i]) == 2),
            key=d.__getitem__,
        )
        w = d[other] + 1
        e = distances(other)
        out = [[-1] * w for _ in range(n // w)]
        for i in range(n):
            x = (d[i] + e[i] - w + 1) // 2
            out[x][d[i] - x] = i
        return out
