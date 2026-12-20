class Solution:
    def minimumDeletions(self, nums):
        n = len(nums)
        i, j = nums.index(min(nums)), nums.index(max(nums))
        if i > j:
            i, j = j, i
        return min(j + 1, n - i, i + 1 + n - j)
