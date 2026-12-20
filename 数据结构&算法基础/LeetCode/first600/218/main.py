from heapq import heappush, heappop


class Solution:
    def getSkyline(self, buildings):
        xs = sorted({x for l, r, _ in buildings for x in (l, r)})
        heap, result = [], []
        i = 0
        for x in xs:
            while i < len(buildings) and buildings[i][0] == x:
                l, r, h = buildings[i]
                heappush(heap, (-h, r))
                i += 1
            while heap and heap[0][1] <= x:
                heappop(heap)
            y = -heap[0][0] if heap else 0
            if not result or y != result[-1][1]:
                result.append([x, y])
        return result
