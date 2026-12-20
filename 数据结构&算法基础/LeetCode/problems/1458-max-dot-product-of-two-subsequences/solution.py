class Solution:
    def maxDotProduct(self, nums1, nums2):
        if len(nums1) < len(nums2):
            nums1, nums2 = nums2, nums1
        dp = [-float("inf")] * (len(nums2) + 1)
        for x in nums1:
            diag = -float("inf")
            for j, y in enumerate(nums2, 1):
                up = dp[j]
                value = x * y + max(0, diag)
                dp[j] = max(up, dp[j - 1], value)
                diag = up
        return dp[-1]
