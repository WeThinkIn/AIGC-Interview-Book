class Solution:
    def findDiagonalOrder(self, mat):
        m, n = len(mat), len(mat[0])
        out = []
        for s in range(m + n - 1):
            lo = max(0, s - n + 1)
            hi = min(s, m - 1)
            for i in range(lo, hi + 1) if s % 2 else range(hi, lo - 1, -1):
                out.append(mat[i][s - i])
        return out
