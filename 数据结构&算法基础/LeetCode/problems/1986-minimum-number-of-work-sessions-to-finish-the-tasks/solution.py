class Solution:
    def minSessions(self, tasks, sessionTime):
        n = len(tasks)
        dp = [(0, 0)] * (1 << n)
        for mask in range(1, 1 << n):
            best = (n + 1, 0)
            bits = mask
            while bits:
                b = bits & -bits
                x = tasks[b.bit_length() - 1]
                count, used = dp[mask ^ b]
                if not count or used + x > sessionTime:
                    cand = count + 1, x
                else:
                    cand = count, used + x
                if cand < best:
                    best = cand
                bits -= b
            dp[mask] = best
        return dp[-1][0]
