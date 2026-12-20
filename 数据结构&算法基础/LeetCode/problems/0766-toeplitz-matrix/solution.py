class Solution:
    def isToeplitzMatrix(self, matrix):
        for i in range(1, len(matrix)):
            row, prev = matrix[i], matrix[i - 1]
            for j in range(1, len(row)):
                if row[j] != prev[j - 1]:
                    return False
        return True
