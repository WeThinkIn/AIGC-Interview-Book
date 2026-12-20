class Solution:
    def maxUncrossedLines(self, nums1, nums2):
        if len(nums2) > len(nums1):
            nums1, nums2 = nums2, nums1
        dp = [0] * (len(nums2) + 1)
        for a in nums1:
            diag = 0
            for j, b in enumerate(nums2, 1):
                up = dp[j]
                if a == b:
                    dp[j] = diag + 1
                elif dp[j - 1] > up:
                    dp[j] = dp[j - 1]
                diag = up
        return dp[-1]
