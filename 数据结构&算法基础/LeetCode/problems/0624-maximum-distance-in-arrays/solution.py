class Solution:
    def maxDistance(self, arrays):
        lo, hi = arrays[0][0], arrays[0][-1]
        best = 0
        for i in range(1, len(arrays)):
            row = arrays[i]
            best = max(best, row[-1] - lo, hi - row[0])
            lo = min(lo, row[0])
            hi = max(hi, row[-1])
        return best
