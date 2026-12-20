class Solution:
    def maxDistance(self, nums1, nums2):
        i = ans = 0
        for j, x in enumerate(nums2):
            while i < len(nums1) and nums1[i] > x:
                i += 1
            if i == len(nums1):
                break
            ans = max(ans, j - i)
        return ans
