class Solution:
    def movesToMakeZigzag(self, nums):
        cost = [0, 0]
        n = len(nums)
        for i, x in enumerate(nums):
            a = nums[i - 1] if i else float("inf")
            b = nums[i + 1] if i + 1 < n else float("inf")
            cost[i % 2] += max(0, x - min(a, b) + 1)
        return min(cost)
