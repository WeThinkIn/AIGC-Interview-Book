class Solution:
    def minSwap(self, nums1, nums2):
        keep, swap = 0, 1
        for i in range(1, len(nums1)):
            a = b = len(nums1) + 1
            if nums1[i] > nums1[i - 1] and nums2[i] > nums2[i - 1]:
                a, b = keep, swap + 1
            if nums1[i] > nums2[i - 1] and nums2[i] > nums1[i - 1]:
                a, b = min(a, swap), min(b, keep + 1)
            keep, swap = a, b
        return min(keep, swap)
