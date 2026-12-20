class Solution:
    def maximumSubarraySum(self, nums, k):
        last = {}
        left = total = best = 0
        for i, x in enumerate(nums):
            total += x
            start = max(last.get(x, -1) + 1, i - k + 1)
            while left < start:
                total -= nums[left]
                left += 1
            last[x] = i
            if i - left + 1 == k and total > best:
                best = total
        return best
