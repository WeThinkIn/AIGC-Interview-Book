from heapq import nlargest, nsmallest


class Solution:
    def maxProductDifference(self, nums):
        a, b = nlargest(2, nums)
        c, d = nsmallest(2, nums)
        return a * b - c * d
