class Solution:
    def slowestKey(self, releaseTimes, keysPressed):
        prev = 0
        best = (0, "")
        for t, c in zip(releaseTimes, keysPressed):
            best = max(best, (t - prev, c))
            prev = t
        return best[1]
