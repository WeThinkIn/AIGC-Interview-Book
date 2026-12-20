from collections import Counter


class Solution:
    def maxEqualRowsAfterFlips(self, matrix):
        counts = Counter(tuple(x ^ row[0] for x in row) for row in matrix)
        return max(counts.values())
