from heapq import heappop, heappush


class Solution:
    def maxPoints(self, grid, queries):
        m, n = len(grid), len(grid[0])
        heap = [(grid[0][0], 0, 0)]
        grid[0][0] = 0
        counts = [0] * len(queries)
        score = 0
        for p in sorted(range(len(queries)), key=queries.__getitem__):
            limit = queries[p]
            while heap and heap[0][0] < limit:
                value, i, j = heappop(heap)
                score += 1
                for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b]:
                        heappush(heap, (grid[a][b], a, b))
                        grid[a][b] = 0
            counts[p] = score
        return counts
