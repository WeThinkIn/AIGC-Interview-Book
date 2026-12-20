class Solution:
    def maximumElementAfterDecrementingAndRearranging(self, arr):
        n = len(arr)
        freq = [0] * (n + 1)
        for x in arr:
            freq[min(x, n)] += 1
        best = 0
        for i, c in enumerate(freq):
            best = min(i, best + c)
        return best
