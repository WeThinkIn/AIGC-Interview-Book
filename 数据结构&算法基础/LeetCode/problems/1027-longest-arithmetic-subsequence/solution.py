class Solution:
    def longestArithSeqLength(self, nums):
        dp = {}
        best = 1
        for x in nums:
            row = dp.get(x, {})
            for y, prev in dp.items():
                d = x - y
                length = prev.get(d, 1) + 1
                row[d] = length
                if length > best:
                    best = length
            dp[x] = row
        return best
