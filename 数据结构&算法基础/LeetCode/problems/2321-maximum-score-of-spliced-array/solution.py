class Solution:
    def maximumsSplicedArray(self, nums1, nums2):
        gain1 = gain2 = best1 = best2 = 0
        for x, y in zip(nums1, nums2):
            d = y - x
            gain1 = max(0, gain1 + d)
            gain2 = max(0, gain2 - d)
            if gain1 > best1:
                best1 = gain1
            if gain2 > best2:
                best2 = gain2
        return max(sum(nums1) + best1, sum(nums2) + best2)
