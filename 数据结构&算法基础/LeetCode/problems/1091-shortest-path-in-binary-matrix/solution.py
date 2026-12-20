class Solution:
    def shortestPathBinaryMatrix(self, grid):
        n = len(grid)
        if grid[0][0] or grid[-1][-1]:
            return -1
        grid[0][0] = 1
        q = [(0, 0)]
        distance = 1
        while q:
            nxt = []
            for i, j in q:
                if i == j == n - 1:
                    return distance
                for x in range(max(0, i - 1), min(i + 2, n)):
                    for y in range(max(0, j - 1), min(j + 2, n)):
                        if grid[x][y] == 0:
                            grid[x][y] = 1
                            nxt.append((x, y))
            distance += 1
            q = nxt
        return -1
