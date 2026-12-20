class Solution:
    def minDays(self, grid):
        m, n = len(grid), len(grid[0])
        land = {(i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x}
        if not land:
            return 0
        if len(land) == 1:
            return 1
        start = next(iter(land))
        dis = {start: 0}
        low = {start: 0}
        parent = {start: None}
        count = 0
        cut = False

        def around(p):
            x, y = p
            return iter(((x + 1, y), (x - 1, y), (x, y - 1), (x, y + 1)))

        stack = [(start, around(start))]
        while stack:
            u, adj = stack[-1]
            v = next(adj, None)
            if v is None:
                stack.pop()
                p = parent[u]
                if p is not None:
                    low[p] = min(low[p], low[u])
                    if p != start and low[u] >= dis[p]:
                        cut = True
            elif v in land and v != parent[u]:
                if v in dis:
                    low[u] = min(low[u], dis[v])
                else:
                    if u == start:
                        count += 1
                    dis[v] = low[v] = len(dis)
                    parent[v] = u
                    stack.append((v, around(v)))
        if len(dis) != len(land):
            return 0
        return 1 if cut or count > 1 else 2
