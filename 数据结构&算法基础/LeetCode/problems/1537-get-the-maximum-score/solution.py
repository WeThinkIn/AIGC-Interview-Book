class Solution:
    def maxSum(self, nums1, nums2):
        i = j = left = right = 0
        while i < len(nums1) and j < len(nums2):
            x, y = nums1[i], nums2[j]
            if x < y:
                left += x
                i += 1
            elif y < x:
                right += y
                j += 1
            else:
                left = right = max(left, right) + x
                i += 1
                j += 1
        while i < len(nums1):
            left += nums1[i]
            i += 1
        while j < len(nums2):
            right += nums2[j]
            j += 1
        return max(left, right) % 1000000007
