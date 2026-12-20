from bisect import bisect_left, bisect_right
from operator import itemgetter


class Solution:
    def searchMatrix(self, matrix: list[list[int]], target: int) -> bool:
        lo = bisect_left(matrix, target, key=itemgetter(-1))
        hi = bisect_right(matrix, target, lo, key=itemgetter(0))
        for i in range(lo, hi):
            row = matrix[i]
            if row[bisect_left(row, target)] == target:
                return True
        return False
