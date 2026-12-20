from heapq import heappush, heappop


class Solution:
    def maxEvents(self, events):
        events.sort()
        i = day = ans = 0
        ends = []
        while i < len(events) or ends:
            if not ends:
                day = events[i][0]
            while i < len(events) and events[i][0] <= day:
                heappush(ends, events[i][1])
                i += 1
            while ends and ends[0] < day:
                heappop(ends)
            if ends:
                heappop(ends)
                day += 1
                ans += 1
        return ans
