class Solution:
    def checkValid(self, matrix):
        n = len(matrix)
        return all(len(set(row)) == n for row in matrix) and all(
            len(set(col)) == n for col in zip(*matrix)
        )
