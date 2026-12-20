class Solution:
    def findSubsequences(self, nums):
        seq = {()}
        for x in nums:
            seq.update([p + (x,) for p in seq if not p or p[-1] <= x])
        return [list(p) for p in seq if len(p) > 1]
