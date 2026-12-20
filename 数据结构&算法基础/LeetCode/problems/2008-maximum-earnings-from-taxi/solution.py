from bisect import bisect_right


class Solution:
    def maxTaxiEarnings(self, n, rides):
        rides = sorted(rides, key=lambda q: q[1])
        ends = [0]
        profit = [0]
        for x, y, tip in rides:
            value = profit[bisect_right(ends, x) - 1] + y - x + tip
            if value > profit[-1]:
                if ends[-1] == y:
                    profit[-1] = value
                else:
                    ends.append(y)
                    profit.append(value)
        return profit[-1]
