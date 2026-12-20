from collections import deque


class Solution:
    def buildMatrix(self, k, rowConditions, colConditions):
        def order(pairs):
            nxt = [[] for _ in range(k + 1)]
            degree = [0] * (k + 1)
            for a, b in pairs:
                nxt[a].append(b)
                degree[b] += 1
            queue = deque(i for i in range(1, k + 1) if not degree[i])
            result = []
            while queue:
                u = queue.popleft()
                result.append(u)
                for v in nxt[u]:
                    degree[v] -= 1
                    if degree[v] == 0:
                        queue.append(v)
            return result

        rows = order(rowConditions)
        cols = order(colConditions)
        if len(rows) < k or len(cols) < k:
            return []
        pos = {x: i for i, x in enumerate(cols)}
        out = [[0] * k for _ in range(k)]
        for i, v in enumerate(rows):
            out[i][pos[v]] = v
        return out
