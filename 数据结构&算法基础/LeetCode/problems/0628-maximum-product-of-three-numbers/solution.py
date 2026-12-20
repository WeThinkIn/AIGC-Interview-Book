from heapq import nlargest, nsmallest


class Solution:
    def maximumProduct(self, nums):
        a, b, c = nlargest(3, nums)
        x, y = nsmallest(2, nums)
        return max(a * b * c, a * x * y)
