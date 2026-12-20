class Solution:
    def minSpaceWastedKResizing(self, nums, k):
        n = len(nums)
        if k >= n - 1:
            return 0
        inf = float("inf")
        dp = [0] + [inf] * n
        for g in range(1, k + 2):
            cur = [inf] * (n + 1)
            for end in range(g, n + 1):
                peak = 0
                best = inf
                for start in range(end - 1, g - 2, -1):
                    if nums[start] > peak:
                        peak = nums[start]
                    cost = dp[start] + (end - start) * peak
                    if cost < best:
                        best = cost
                cur[end] = best
            dp = cur
        return dp[n] - sum(nums)
