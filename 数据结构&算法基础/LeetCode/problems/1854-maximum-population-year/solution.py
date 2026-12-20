class Solution:
    def maximumPopulation(self, logs):
        delta = [0] * 101
        for l, r in logs:
            delta[l - 1950] += 1
            delta[r - 1950] -= 1
        best = cur = 0
        for i, x in enumerate(delta):
            cur += x
            if cur > best:
                year, best = i + 1950, cur
        return year
