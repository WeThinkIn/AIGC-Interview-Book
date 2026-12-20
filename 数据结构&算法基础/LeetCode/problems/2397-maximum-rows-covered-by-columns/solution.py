from itertools import combinations


class Solution:
    def maximumRows(self, matrix, numSelect):
        n = len(matrix[0])
        rows = [sum(bit << j for j, bit in enumerate(row)) for row in matrix]
        best = 0
        for cols in combinations(range(n), numSelect):
            mask = sum(1 << j for j in cols)
            count = sum(x & mask == x for x in rows)
            if count > best:
                best = count
        return best
