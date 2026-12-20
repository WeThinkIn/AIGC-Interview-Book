class Solution:
    def threeSumSmaller(self, nums, target):
        nums.sort()
        ans = 0
        for i, x in enumerate(nums):
            left = i + 1
            right = len(nums) - 1
            while left < right:
                if x + nums[left] + nums[right] < target:
                    ans += right - left
                    left += 1
                else:
                    right -= 1
        return ans
