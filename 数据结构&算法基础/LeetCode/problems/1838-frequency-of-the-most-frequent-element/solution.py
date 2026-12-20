class Solution:
    def maxFrequency(self, nums, k):
        a = sorted(nums)
        left = total = 0
        for i, x in enumerate(a):
            total += x
            if x * (i - left + 1) - total > k:
                total -= a[left]
                left += 1
        return len(a) - left
