from heapq import nlargest, nsmallest


class Solution:
    def minDifference(self, nums):
        if len(nums) <= 4:
            return 0
        small = nsmallest(4, nums)
        large = nlargest(4, nums)
        return min(large[3 - i] - small[i] for i in range(4))
