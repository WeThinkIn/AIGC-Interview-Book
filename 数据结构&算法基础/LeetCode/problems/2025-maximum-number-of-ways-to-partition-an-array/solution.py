from collections import Counter


class Solution:
    def waysToPartition(self, nums, k):
        total = sum(nums)
        right = Counter()
        prefix = 0
        for i in range(len(nums) - 1):
            prefix += nums[i]
            right[2 * prefix - total] += 1
        best = right[0]
        left = Counter()
        prefix = 0
        for i, x in enumerate(nums):
            delta = k - x
            best = max(best, left[delta] + right[-delta])
            if i + 1 < len(nums):
                prefix += x
                gap = 2 * prefix - total
                right[gap] -= 1
                left[gap] += 1
        return best
