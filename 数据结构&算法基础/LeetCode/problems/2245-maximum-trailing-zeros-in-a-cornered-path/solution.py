class Solution:
    def maxTrailingZeros(self, grid):
        m, n = len(grid), len(grid[0])
        factors = [(0, 0)] * 1001
        for x in range(1, 1001):
            a = (x & -x).bit_length() - 1
            b = 1 + factors[x // 5][1] if x % 5 == 0 else 0
            factors[x] = (a, b)
        col2 = [0] * n
        col5 = [0] * n
        for row in grid:
            for j, x in enumerate(row):
                a, b = factors[x]
                col2[j] += a
                col5[j] += b
        up2 = [0] * n
        up5 = [0] * n
        best = 0
        for row in grid:
            right2 = right5 = 0
            for x in row:
                a, b = factors[x]
                right2 += a
                right5 += b
            left2 = left5 = 0
            for j, x in enumerate(row):
                a, b = factors[x]
                u, v = up2[j], up5[j]
                d, e = col2[j] - u - a, col5[j] - v - b
                left2 += a
                left5 += b
                best = max(
                    best,
                    min(u + left2, v + left5),
                    min(u + right2, v + right5),
                    min(d + left2, e + left5),
                    min(d + right2, e + right5),
                )
                right2 -= a
                right5 -= b
                up2[j] += a
                up5[j] += b
        return best
