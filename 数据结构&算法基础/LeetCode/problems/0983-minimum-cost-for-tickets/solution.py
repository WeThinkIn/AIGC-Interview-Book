from collections import deque


class Solution:
    def mincostTickets(self, days, costs):
        week = deque()
        month = deque()
        best = 0
        for day in days:
            while week and week[0][0] + 7 <= day:
                week.popleft()
            while month and month[0][0] + 30 <= day:
                month.popleft()
            week.append((day, best + costs[1]))
            month.append((day, best + costs[2]))
            best = min(best + costs[0], week[0][1], month[0][1])
        return best
