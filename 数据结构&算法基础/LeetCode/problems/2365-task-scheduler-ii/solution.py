class Solution:
    def taskSchedulerII(self, tasks, space):
        day = 0
        last = {}
        for x in tasks:
            day = max(day + 1, last.get(x, -space) + space + 1)
            last[x] = day
        return day
