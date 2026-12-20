class Solution:
    def minimumWhiteTiles(self, floor, numCarpets, carpetLen):
        n = len(floor)
        w = carpetLen
        if numCarpets * w >= n:
            return 0
        dp = [0]
        for x in floor:
            dp.append(dp[-1] + (x == "1"))
        for count in range(1, numCarpets + 1):
            cur = [0] * (n + 1)
            for i in range(count * w + 1, n + 1):
                cur[i] = min(cur[i - 1] + (floor[i - 1] == "1"), dp[i - w])
            dp = cur
        return dp[n]
