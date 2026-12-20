from bisect import bisect_left


class Solution:
    def searchMatrix(self, matrix, target):
        end = len(matrix[0])
        for row in matrix:
            if row[0] > target:
                break
            if row[end - 1] < target:
                continue
            end = bisect_left(row, target, 0, end)
            if row[end] == target:
                return True
            if not end:
                break
        return False
