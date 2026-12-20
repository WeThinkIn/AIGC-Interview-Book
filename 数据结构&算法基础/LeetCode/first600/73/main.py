class Solution:
    def setZeroes(self, matrix: list[list[int]]) -> None:
        first_row = 0 in matrix[0]
        first_col = any(row[0] == 0 for row in matrix)
        rows, cols = len(matrix), len(matrix[0])
        for i in range(1, rows):
            for j in range(1, cols):
                if matrix[i][j] == 0:
                    matrix[i][0] = matrix[0][j] = 0
        for i in range(1, rows):
            for j in range(1, cols):
                if matrix[i][0] == 0 or matrix[0][j] == 0:
                    matrix[i][j] = 0
        if first_row:
            for j in range(cols):
                matrix[0][j] = 0
        if first_col:
            for row in matrix:
                row[0] = 0
