class Solution:
    def rotate(self, matrix: list[list[int]]) -> None:
        n = len(matrix)
        for i in range(n // 2):
            r = n - 1 - i
            for j in range(i, r):
                c = n - 1 - j
                saved = matrix[i][j]
                matrix[i][j] = matrix[c][i]
                matrix[c][i] = matrix[r][c]
                matrix[r][c] = matrix[j][r]
                matrix[j][r] = saved
