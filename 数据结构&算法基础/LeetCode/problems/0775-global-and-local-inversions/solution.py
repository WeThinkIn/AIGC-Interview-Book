class Solution:
    def isIdealPermutation(self, nums):
        return all(abs(i - v) <= 1 for i, v in enumerate(nums))
