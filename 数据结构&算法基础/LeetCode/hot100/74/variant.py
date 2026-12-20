from bisect import bisect_left
from operator import itemgetter


class Solution:
    def searchMatrix(self, matrix, target):
        i = bisect_left(matrix, target, key=itemgetter(-1))
        if i == len(matrix):
            return False
        row = matrix[i]
        j = bisect_left(row, target)
        return row[j] == target
