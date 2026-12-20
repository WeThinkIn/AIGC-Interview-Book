class Solution:
    def countSubIslands(self, grid1, grid2):
        m, n = len(grid2), len(grid2[0])
        ans = 0
        for i in range(m):
            for j in range(n):
                if not grid2[i][j]:
                    continue
                stack = [(i, j)]
                grid2[i][j] = 0
                ok = 1
                while stack:
                    x, y = stack.pop()
                    ok &= grid1[x][y]
                    for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if 0 <= a < m and 0 <= b < n and grid2[a][b]:
                            grid2[a][b] = 0
                            stack.append((a, b))
                ans += ok
        return ans
