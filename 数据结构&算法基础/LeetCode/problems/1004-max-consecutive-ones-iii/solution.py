class Solution:
    def longestOnes(self, nums, k):
        left = 0
        for v in nums:
            if v == 0:
                k -= 1
            if k < 0:
                if nums[left] == 0:
                    k += 1
                left += 1
        return len(nums) - left
