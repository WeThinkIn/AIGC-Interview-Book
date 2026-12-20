class Solution:
    def longestNiceSubarray(self, nums):
        used = left = best = 0
        for i, x in enumerate(nums):
            while used & x:
                used ^= nums[left]
                left += 1
            used |= x
            if i - left + 1 > best:
                best = i - left + 1
        return best
