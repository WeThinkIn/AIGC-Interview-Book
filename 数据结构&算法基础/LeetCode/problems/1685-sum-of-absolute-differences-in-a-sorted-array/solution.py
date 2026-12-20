class Solution:
    def getSumAbsoluteDifferences(self, nums):
        n = len(nums)
        total = sum(nums)
        left = 0
        ans = []
        for i, x in enumerate(nums):
            ans.append(x * (2 * i - n) + total - 2 * left)
            left += x
        return ans
