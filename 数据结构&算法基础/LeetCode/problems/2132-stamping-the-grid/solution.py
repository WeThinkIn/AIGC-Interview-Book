class Solution:
    def possibleToStamp(self, grid, stampHeight, stampWidth):
        m, n = len(grid), len(grid[0])
        h, w = stampHeight, stampWidth
        if h > m or w > n:
            return all(0 not in row for row in grid)
        prefix = [[0] * (n + 1) for _ in range(m + 1)]
        for i, row in enumerate(grid):
            top, cur = prefix[i], prefix[i + 1]
            s = 0
            for j, x in enumerate(row, 1):
                s += x
                cur[j] = top[j] + s
        diff = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m - h + 1):
            top, bottom = prefix[i], prefix[i + h]
            a, b = diff[i], diff[i + h]
            for j in range(n - w + 1):
                if bottom[j + w] - bottom[j] == top[j + w] - top[j]:
                    a[j] += 1
                    a[j + w] -= 1
                    b[j] -= 1
                    b[j + w] += 1
        above = [0] * n
        for i, row in enumerate(grid):
            s = 0
            for j, x in enumerate(row):
                s += diff[i][j]
                above[j] += s
                if not x and not above[j]:
                    return False
        return True
