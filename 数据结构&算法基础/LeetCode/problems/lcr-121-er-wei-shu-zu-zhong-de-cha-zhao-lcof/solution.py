class Solution:
    def findTargetIn2DPlants(self, matrix: list[list[int]], target: int) -> bool:
        if not matrix:
            return False
        i, j = 0, len(matrix[0]) - 1
        while i < len(matrix) and j >= 0:
            x = matrix[i][j]
            if x == target:
                return True
            if x < target:
                i += 1
            else:
                j -= 1
        return False
