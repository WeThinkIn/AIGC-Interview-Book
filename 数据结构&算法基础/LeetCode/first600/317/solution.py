class Solution:
    def shortestDistance(self, grid):
        m, n = len(grid), len(grid[0])
        total = [[0] * n for _ in grid]
        reach = [[0] * n for _ in grid]
        done = 0
        best = -1
        for i, row in enumerate(grid):
            for j, cell in enumerate(row):
                if cell != 1:
                    continue
                best = -1
                q = [(i, j, 0)]
                for x, y, d in q:
                    for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if (
                            0 <= a < m
                            and 0 <= b < n
                            and grid[a][b] == 0
                            and reach[a][b] == done
                        ):
                            reach[a][b] += 1
                            total[a][b] += d + 1
                            if best < 0 or total[a][b] < best:
                                best = total[a][b]
                            q.append((a, b, d + 1))
                if best < 0:
                    return -1
                done += 1
        return best
