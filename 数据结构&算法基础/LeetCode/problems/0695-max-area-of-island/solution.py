class Solution:
    def maxAreaOfIsland(self, grid):
        h, w = len(grid), len(grid[0])
        best = 0
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if not v:
                    continue
                row[j] = 0
                area = 0
                stack = [(i, j)]
                while stack:
                    r, c = stack.pop()
                    area += 1
                    for x, y in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= x < h and 0 <= y < w and grid[x][y]:
                            grid[x][y] = 0
                            stack.append((x, y))
                if area > best:
                    best = area
        return best
