class Solution:
    def minOperations(self, nums):
        a = sorted(set(nums))
        left = 0
        for i, x in enumerate(a):
            if x - a[left] >= len(nums):
                left += 1
        return len(nums) - len(a) + left
