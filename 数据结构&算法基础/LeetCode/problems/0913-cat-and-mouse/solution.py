from collections import deque


class Solution:
    def catMouseGame(self, graph):
        n = len(graph)
        win = [[[0, 0] for _ in graph] for _ in graph]
        remain = [
            [[len(graph[x]), len(graph[y]) - (0 in graph[y])] for y in range(n)]
            for x in range(n)
        ]
        q = deque()
        for y in range(1, n):
            for t in (0, 1):
                win[0][y][t] = 1
                win[y][y][t] = 2
                q.append((0, y, t))
                q.append((y, y, t))
        while q:
            x, y, t = q.popleft()
            who = win[x][y][t]
            prev = 1 - t
            if t == 1:
                parents = ((p, y) for p in graph[x])
            else:
                parents = ((x, p) for p in graph[y] if p)
            for a, b in parents:
                if win[a][b][prev]:
                    continue
                remain[a][b][prev] -= 1
                if who == prev + 1 or not remain[a][b][prev]:
                    win[a][b][prev] = who
                    q.append((a, b, prev))
        return win[1][2][0]
