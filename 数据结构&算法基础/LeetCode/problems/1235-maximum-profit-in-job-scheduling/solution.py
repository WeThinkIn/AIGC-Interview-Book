from bisect import bisect_right


class Solution:
    def jobScheduling(self, startTime, endTime, profit):
        jobs = sorted(zip(endTime, startTime, profit))
        ends = [0]
        dp = [0]
        for end, start, gain in jobs:
            value = dp[bisect_right(ends, start) - 1] + gain
            if value > dp[-1]:
                ends.append(end)
                dp.append(value)
        return dp[-1]
