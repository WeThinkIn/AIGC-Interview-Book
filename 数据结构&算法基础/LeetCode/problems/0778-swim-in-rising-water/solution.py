from heapq import heappop, heappush


class Solution:
    def swimInWater(self, grid):
        n = len(grid)
        seen = {(0, 0)}
        frontier = [(grid[0][0], 0, 0)]
        water = 0
        while frontier:
            height, i, j = heappop(frontier)
            water = max(water, height)
            if i == j == n - 1:
                return water
            for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= x < n and 0 <= y < n and (x, y) not in seen:
                    seen.add((x, y))
                    heappush(frontier, (grid[x][y], x, y))
