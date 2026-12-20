class Solution:
    def minOperations(self, nums, x):
        goal = sum(nums) - x
        if goal < 0:
            return -1
        if goal == 0:
            return len(nums)
        left = total = 0
        best = -1
        for i, v in enumerate(nums):
            total += v
            while total > goal:
                total -= nums[left]
                left += 1
            if total == goal:
                best = max(best, i - left + 1)
        return len(nums) - best if best >= 0 else -1
