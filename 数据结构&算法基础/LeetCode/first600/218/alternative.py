from heapq import heappush, heappop


class Solution:
    def getSkyline(self, buildings):
        ans = []
        heap = []
        i = 0
        n = len(buildings)
        while i < n or heap:
            if i < n and (not heap or buildings[i][0] <= heap[0][1]):
                x = buildings[i][0]
                while i < n and buildings[i][0] == x:
                    _, r, h = buildings[i]
                    heappush(heap, (-h, r))
                    i += 1
            else:
                x = heap[0][1]
            while heap and heap[0][1] <= x:
                heappop(heap)
            h = -heap[0][0] if heap else 0
            if not ans or ans[-1][1] != h:
                ans.append([x, h])
        return ans
