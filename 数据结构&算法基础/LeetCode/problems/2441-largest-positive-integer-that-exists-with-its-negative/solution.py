class Solution:
    def findMaxK(self, nums):
        values = set(nums)
        return max((x for x in values if x > 0 and -x in values), default=-1)
