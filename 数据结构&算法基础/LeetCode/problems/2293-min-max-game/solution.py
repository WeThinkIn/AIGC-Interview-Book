class Solution:
    def minMaxGame(self, nums):
        length = len(nums)
        while length > 1:
            length //= 2
            for i in range(length):
                a, b = nums[2 * i], nums[2 * i + 1]
                nums[i] = max(a, b) if i % 2 else min(a, b)
        return nums[0]
