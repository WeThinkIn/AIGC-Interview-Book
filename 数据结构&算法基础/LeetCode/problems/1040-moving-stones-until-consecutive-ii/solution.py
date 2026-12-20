class Solution:
    def numMovesStonesII(self, stones):
        stones.sort()
        n = len(stones)
        most = max(stones[-2] - stones[0], stones[-1] - stones[1]) - n + 2
        best = n
        left = 0
        for right, x in enumerate(stones):
            while x - stones[left] >= n:
                left += 1
            kept = right - left + 1
            if kept == n - 1 and x - stones[left] == n - 2:
                cost = 2
            else:
                cost = n - kept
            best = min(best, cost)
        return [best, most]
