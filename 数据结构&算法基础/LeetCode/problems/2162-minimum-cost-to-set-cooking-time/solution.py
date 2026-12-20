class Solution:
    def minCostSetTime(self, startAt, moveCost, pushCost, targetSeconds):
        m, s = divmod(targetSeconds, 60)
        best = float("inf")
        for minutes, seconds in ((m, s), (m - 1, s + 60)):
            if 0 <= minutes <= 99 and seconds <= 99:
                prev = str(startAt)
                cost = 0
                for ch in str(100 * minutes + seconds):
                    cost += pushCost + moveCost * (ch != prev)
                    prev = ch
                best = min(best, cost)
        return best
