class Solution:
    def minDifficulty(self, jobDifficulty, d):
        n = len(jobDifficulty)
        if n < d:
            return -1
        old = [0] + [float("inf")] * n
        for day in range(1, d + 1):
            stack = []
            new = [float("inf")] * (n + 1)
            for i in range(day - 1, n):
                x = jobDifficulty[i]
                prefix = old[i]
                while stack and stack[-1][0] <= x:
                    prefix = min(prefix, stack.pop()[1])
                best = prefix + x
                if stack:
                    best = min(best, stack[-1][2])
                new[i + 1] = best
                stack.append((x, prefix, best))
            old = new
        return old[n]
