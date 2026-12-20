from heapq import heappush, heappop


class Solution:
    def furthestBuilding(self, heights, bricks, ladders):
        q = []
        for i in range(len(heights) - 1):
            gap = heights[i + 1] - heights[i]
            if gap <= 0:
                continue
            heappush(q, gap)
            if len(q) > ladders:
                bricks -= heappop(q)
            if bricks < 0:
                return i
        return len(heights) - 1
