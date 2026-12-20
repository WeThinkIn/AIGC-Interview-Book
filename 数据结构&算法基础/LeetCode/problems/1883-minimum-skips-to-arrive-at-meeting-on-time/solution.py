class Solution:
    def minSkips(self, dist, speed, hoursBefore):
        deadline = speed * hoursBefore
        if sum(dist) > deadline:
            return -1
        n = len(dist)
        dp = [0] + [deadline + 1] * (n - 1)
        for i in range(n - 1):
            d = dist[i]
            for j in range(i + 1, -1, -1):
                wait = (dp[j] + d + speed - 1) // speed * speed
                dp[j] = min(wait, dp[j - 1] + d) if j else wait
        return next(j for j, t in enumerate(dp) if t + dist[-1] <= deadline)
