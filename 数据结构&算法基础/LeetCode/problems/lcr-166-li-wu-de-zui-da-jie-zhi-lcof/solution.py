class Solution:
    def jewelleryValue(self, frame):
        dp = [0] * (len(frame[0]) + 1)
        for row in frame:
            for j, value in enumerate(row, 1):
                dp[j] = max(dp[j - 1], dp[j]) + value
        return dp[-1]
