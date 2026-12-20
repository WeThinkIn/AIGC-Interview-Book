class Solution:
    def luckyNumbers(self, matrix):
        v = max(map(min, matrix))
        row = next(row for row in matrix if min(row) == v)
        j = row.index(v)
        return [v] if all(r[j] <= v for r in matrix) else []
