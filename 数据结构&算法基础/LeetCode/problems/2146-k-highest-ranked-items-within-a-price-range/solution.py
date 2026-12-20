from heapq import nsmallest


class Solution:
    def highestRankedKItems(self, grid, pricing, start, k):
        m, n = len(grid), len(grid[0])
        lo, hi = pricing
        x, y = start
        level = [(x, y, grid[x][y])]
        grid[x][y] = 0
        ans = []
        while level:
            picks = []
            nxt = []
            for i, j, price in level:
                if lo <= price <= hi:
                    picks.append((price, i, j))
                for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b]:
                        nxt.append((a, b, grid[a][b]))
                        grid[a][b] = 0
            ans.extend([i, j] for _, i, j in nsmallest(k - len(ans), picks))
            if len(ans) == k:
                break
            level = nxt
        return ans
