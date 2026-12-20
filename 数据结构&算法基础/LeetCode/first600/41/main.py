class Solution:
    def firstMissingPositive(self, nums: list[int]) -> int:
        n = len(nums)
        for i in range(n):
            while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
                goal = nums[i] - 1
                nums[goal], nums[i] = nums[i], nums[goal]
        for i, x in enumerate(nums, 1):
            if x != i:
                return i
        return n + 1
