from collections import Counter


class Solution:
    def unequalTriplets(self, nums):
        left = total = 0
        right = len(nums)
        for c in Counter(nums).values():
            right -= c
            total += left * c * right
            left += c
        return total
