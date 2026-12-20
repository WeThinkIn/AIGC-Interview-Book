class Solution:
    def specialArray(self, nums):
        n = len(nums)
        bins = [0] * (n + 1)
        for x in nums:
            bins[min(n, x)] += 1
        total = 0
        for k in range(n, 0, -1):
            total += bins[k]
            if total == k:
                return k
            if total > k:
                break
        return -1
