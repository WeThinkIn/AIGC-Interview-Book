from heapq import heappop, heappush


class Solution:
    def minimumTime(self, grid):
        if min(grid[0][1], grid[1][0]) > 1:
            return -1
        m, n = len(grid), len(grid[0])
        seen = [bytearray(n) for _ in range(m)]
        seen[0][0] = 1
        q = [(0, 0, 0)]
        while q:
            t, i, j = heappop(q)
            if i == m - 1 and j == n - 1:
                return t
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < m and 0 <= b < n and not seen[a][b]:
                    seen[a][b] = 1
                    nxt = t + 1
                    gate = grid[a][b]
                    if nxt < gate:
                        nxt = gate + ((gate - nxt) & 1)
                    heappush(q, (nxt, a, b))
        return -1
