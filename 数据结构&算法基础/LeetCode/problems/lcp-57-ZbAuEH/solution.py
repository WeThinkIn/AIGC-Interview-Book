class Solution:
    def getMaximumNumber(self, moles):
        events = sorted(moles)
        best = [0] * len(events)
        prefix = 0
        first = 0
        for i, (time, x, y) in enumerate(events):
            while first < i and events[first][0] + 4 <= time:
                prefix = max(prefix, best[first])
                first += 1
            if time < abs(x - 1) + abs(y - 1):
                continue
            prev = prefix
            for j in range(first, i):
                t, a, b = events[j]
                if best[j] > prev and abs(x - a) + abs(y - b) <= time - t:
                    prev = best[j]
            best[i] = prev + 1
        return max(best, default=0)
