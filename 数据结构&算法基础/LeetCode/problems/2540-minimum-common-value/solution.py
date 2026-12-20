class Solution:
    def getCommon(self, nums1, nums2):
        i = j = 0
        while i < len(nums1) and j < len(nums2):
            a, b = nums1[i], nums2[j]
            if a == b:
                return a
            if a < b:
                i += 1
            else:
                j += 1
        return -1
