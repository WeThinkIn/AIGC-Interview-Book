class Solution:
    def generateMatrix(self, n: int) -> list[list[int]]:
        matrix = [[0] * n for _ in range(n)]
        a, b, value = 0, n - 1, 1
        while a < b:
            for col in range(a, b):
                matrix[a][col] = value
                value += 1
            for row in range(a, b):
                matrix[row][b] = value
                value += 1
            for col in range(b, a, -1):
                matrix[b][col] = value
                value += 1
            for row in range(b, a, -1):
                matrix[row][a] = value
                value += 1
            a += 1
            b -= 1
        if a == b:
            matrix[a][a] = value
        return matrix
