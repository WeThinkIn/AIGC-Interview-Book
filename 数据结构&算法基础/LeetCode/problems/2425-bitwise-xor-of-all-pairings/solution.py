from functools import reduce
from operator import xor


class Solution:
    def xorAllNums(self, nums1, nums2):
        ans = 0
        if len(nums1) % 2:
            ans ^= reduce(xor, nums2)
        if len(nums2) % 2:
            ans ^= reduce(xor, nums1)
        return ans
