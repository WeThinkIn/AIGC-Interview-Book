class Solution:
    def maxMatrixSum(self, matrix):
        total = neg = 0
        small = float("inf")
        for row in matrix:
            for x in row:
                v = abs(x)
                total += v
                neg ^= x < 0
                if v < small:
                    small = v
        return total - 2 * small * neg
