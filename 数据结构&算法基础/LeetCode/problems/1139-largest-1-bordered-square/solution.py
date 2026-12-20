class Solution:
    def largest1BorderedSquare(self, grid):
        m, n = len(grid), len(grid[0])
        up = [[0] * n for _ in grid]
        left = [[0] * n for _ in grid]
        best = 0
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if not v:
                    continue
                up[i][j] = 1 + (up[i - 1][j] if i else 0)
                left[i][j] = 1 + (left[i][j - 1] if j else 0)
                side = min(up[i][j], left[i][j])
                while side > best:
                    if up[i][j - side + 1] >= side and left[i - side + 1][j] >= side:
                        best = side
                        break
                    side -= 1
        return best * best
