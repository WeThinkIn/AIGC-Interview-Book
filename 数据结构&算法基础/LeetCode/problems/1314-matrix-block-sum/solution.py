class Solution:
    def matrixBlockSum(self, mat, k):
        m, n = len(mat), len(mat[0])
        p = [[0] * (n + 1) for _ in range(m + 1)]
        for i, r in enumerate(mat, 1):
            total = 0
            for j, x in enumerate(r, 1):
                total += x
                p[i][j] = p[i - 1][j] + total
        bounds = [(max(0, j - k), min(n, j + k + 1)) for j in range(n)]
        out = []
        for i in range(m):
            a, b = p[max(0, i - k)], p[min(m, i + k + 1)]
            out.append([b[r] - b[l] - a[r] + a[l] for l, r in bounds])
        return out
