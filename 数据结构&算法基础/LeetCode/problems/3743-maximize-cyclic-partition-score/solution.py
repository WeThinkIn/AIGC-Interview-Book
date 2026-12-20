class Solution:
    def maximumScore(self, nums, k):
        n = len(nums)
        k = min(k, n // 2)
        if k == 0:
            return 0
        negative = -(10**30)
        best = 0
        for start in (0, 1, 2):
            flat = [negative] * (k + 1)
            up = flat[:]
            down = flat[:]
            (flat, up, down)[start][0] = 0
            for x in nums:
                for i in range(k, 0, -1):
                    up[i] = max(up[i], flat[i] - x)
                    down[i] = max(down[i], flat[i] + x)
                    flat[i] = max(flat[i], up[i - 1] + x, down[i - 1] - x)
                up[0] = max(up[0], flat[0] - x)
                down[0] = max(down[0], flat[0] + x)
            best = max(best, max((flat, up, down)[start][1:]))
        return best
