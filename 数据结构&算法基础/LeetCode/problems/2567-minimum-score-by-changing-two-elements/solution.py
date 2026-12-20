from heapq import nsmallest, nlargest


class Solution:
    def minimizeSum(self, nums):
        a, b, c = nsmallest(3, nums)
        x, y, z = nlargest(3, nums)
        return min(x - c, y - b, z - a)
