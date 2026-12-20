class Solution:
    def minDeletion(self, nums):
        first = None
        kept = 0
        for x in nums:
            if first is None:
                first = x
            elif first != x:
                kept += 2
                first = None
        return len(nums) - kept
