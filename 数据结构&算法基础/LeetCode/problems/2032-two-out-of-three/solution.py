class Solution:
    def twoOutOfThree(self, nums1, nums2, nums3):
        a, b, c = set(nums1), set(nums2), set(nums3)
        return list((a & b) | (b & c) | (c & a))
