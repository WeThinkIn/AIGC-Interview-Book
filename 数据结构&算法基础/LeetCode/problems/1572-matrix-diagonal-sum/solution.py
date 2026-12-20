class Solution:
    def diagonalSum(self, mat):
        n = len(mat)
        ans = sum(row[i] + row[n - 1 - i] for i, row in enumerate(mat))
        return ans - (mat[n // 2][n // 2] if n % 2 else 0)
