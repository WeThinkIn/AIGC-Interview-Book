class Solution:
    def findTheArrayConcVal(self, nums):
        total = 0
        n = len(nums)
        for i in range(n // 2):
            y = nums[-1 - i]
            total += nums[i] * 10 ** len(str(y)) + y
        return total + (nums[n // 2] if n % 2 else 0)
