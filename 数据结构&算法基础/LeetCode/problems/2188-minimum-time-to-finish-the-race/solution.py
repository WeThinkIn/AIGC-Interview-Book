class Solution:
    def minimumFinishTime(self, tires, changeTime, numLaps):
        inf = float("inf")
        best = [inf] * (numLaps + 1)
        bound = min(t[0] for t in tires) + changeTime
        length = 0
        for lap, ratio in tires:
            s = i = 0
            while lap < bound and i < numLaps:
                s += lap
                i += 1
                if s < best[i]:
                    best[i] = s
                lap *= ratio
            length = max(length, i)
        dp = [-changeTime] + [inf] * numLaps
        for i in range(1, numLaps + 1):
            dp[i] = changeTime + min(
                dp[i - j] + best[j] for j in range(1, min(i, length) + 1)
            )
        return dp[-1]
