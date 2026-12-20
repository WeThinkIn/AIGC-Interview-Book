from collections import deque


class Solution:
    def orangesRotting(self, grid):
        q = deque()
        fresh = minutes = 0
        rows, cols = len(grid), len(grid[0])
        for i, row in enumerate(grid):
            for j, value in enumerate(row):
                if value == 1:
                    fresh += 1
                elif value == 2:
                    q.append((i, j))
        while q and fresh:
            minutes += 1
            for _ in range(len(q)):
                i, j = q.popleft()
                for x, y in ((i + 1, j), (i - 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= x < rows and 0 <= y < cols and grid[x][y] == 1:
                        grid[x][y] = 2
                        fresh -= 1
                        q.append((x, y))
        return -1 if fresh else minutes
