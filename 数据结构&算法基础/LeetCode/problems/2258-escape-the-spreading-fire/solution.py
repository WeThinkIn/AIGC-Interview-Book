class Solution:
    def maximumMinutes(self, grid):
        m, n = len(grid), len(grid[0])
        inf = m * n + 1
        fire = [[inf] * n for _ in range(m)]
        person = [[inf] * n for _ in range(m)]
        sources = []
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x == 1:
                    fire[i][j] = 0
                    sources.append((i, j))

        def bfs(d, q):
            for i, j in q:
                step = d[i][j] + 1
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b] == 0 and d[a][b] == inf:
                        d[a][b] = step
                        q.append((a, b))

        person[0][0] = 0
        bfs(person, [(0, 0)])
        t = person[-1][-1]
        if t == inf:
            return -1
        bfs(fire, sources)
        f = fire[-1][-1]
        if f == inf:
            return 10**9
        if f < t:
            return -1
        gap = f - t
        for i, j in ((m - 2, n - 1), (m - 1, n - 2)):
            if person[i][j] == t - 1 and fire[i][j] > f - 1:
                return gap
        return gap - 1
