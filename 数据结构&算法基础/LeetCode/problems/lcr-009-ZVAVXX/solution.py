class Solution:
    def numSubarrayProductLessThanK(self, nums, k):
        if k <= 1:
            return 0
        value = 1
        left = answer = 0
        for right, x in enumerate(nums):
            value *= x
            while value >= k:
                value //= nums[left]
                left += 1
            answer += right - left + 1
        return answer
