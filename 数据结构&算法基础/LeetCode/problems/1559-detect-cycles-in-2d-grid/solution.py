class Solution:
    def containsCycle(self, grid):
        m, n = len(grid), len(grid[0])
        seen = [bytearray(n) for _ in range(m)]
        for i in range(m):
            for j in range(n):
                if seen[i][j]:
                    continue
                seen[i][j] = 1
                stack = [(i, j, -1, -1)]
                while stack:
                    x, y, p, q = stack.pop()
                    for u, v in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                        if (u == p and v == q) or not (0 <= u < m and 0 <= v < n):
                            continue
                        if grid[u][v] != grid[x][y]:
                            continue
                        if seen[u][v]:
                            return True
                        seen[u][v] = 1
                        stack.append((u, v, x, y))
        return False
