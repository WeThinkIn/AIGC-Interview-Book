class Solution:
    def countSubarrays(self, nums, k):
        left = total = ans = 0
        for right, x in enumerate(nums, 1):
            total += x
            while total * (right - left) >= k:
                total -= nums[left]
                left += 1
            ans += right - left
        return ans
