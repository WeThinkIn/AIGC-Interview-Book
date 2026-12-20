from heapq import heappop, heappush, heapify


class Solution:
    def trapRainWater(self, heightMap):
        m, n = len(heightMap), len(heightMap[0])
        if min(m, n) < 3:
            return 0
        seen = [bytearray(n) for _ in heightMap]
        q = []
        for i, row in enumerate(heightMap):
            for j in range(n) if i in (0, m - 1) else (0, n - 1):
                seen[i][j] = 1
                q.append((row[j], i, j))
        heapify(q)
        total = 0
        while q:
            level, i, j = heappop(q)
            flood = [(i, j)]
            for a, b in flood:
                for x, y in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                    if 0 <= x < m and 0 <= y < n and not seen[x][y]:
                        seen[x][y] = 1
                        h = heightMap[x][y]
                        if h <= level:
                            total += level - h
                            flood.append((x, y))
                        else:
                            heappush(q, (h, x, y))
        return total
