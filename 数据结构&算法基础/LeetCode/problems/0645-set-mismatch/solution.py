class Solution:
    def findErrorNums(self, nums):
        n = len(nums)
        unique = sum(set(nums))
        return [sum(nums) - unique, n * (n + 1) // 2 - unique]
