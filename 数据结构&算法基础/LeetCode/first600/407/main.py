from heapq import heapify, heappush, heappop


class Solution:
    def trapRainWater(self, heightMap):
        m, n = len(heightMap), len(heightMap[0])
        if min(m, n) < 3:
            return 0
        seen = [bytearray(n) for _ in range(m)]
        heap = []
        for i in range(m):
            for j in range(n) if i == 0 or i == m - 1 else (0, n - 1):
                heap.append((heightMap[i][j], i, j))
                seen[i][j] = 1
        heapify(heap)
        total = 0
        while heap:
            level, i, j = heappop(heap)
            for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= x < m and 0 <= y < n and not seen[x][y]:
                    seen[x][y] = 1
                    ground = heightMap[x][y]
                    if ground < level:
                        total += level - ground
                    heappush(heap, (max(level, ground), x, y))
        return total
