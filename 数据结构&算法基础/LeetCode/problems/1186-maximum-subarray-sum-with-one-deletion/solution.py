class Solution:
    def maximumSum(self, arr):
        keep = best = arr[0]
        drop = float("-inf")
        for i in range(1, len(arr)):
            x = arr[i]
            drop = max(keep, drop + x)
            keep = max(x, keep + x)
            best = max(best, drop, keep)
        return best
