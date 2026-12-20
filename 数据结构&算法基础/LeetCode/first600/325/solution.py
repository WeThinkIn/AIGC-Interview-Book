class Solution:
    def maxSubArrayLen(self, nums, k):
        first = {0: -1}
        s = best = 0
        for i, x in enumerate(nums):
            s += x
            if s - k in first:
                best = max(best, i - first[s - k])
            first.setdefault(s, i)
        return best
