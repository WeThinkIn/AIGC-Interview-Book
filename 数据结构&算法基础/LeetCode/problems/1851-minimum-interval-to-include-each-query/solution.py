from heapq import heappush, heappop


class Solution:
    def minInterval(self, intervals, queries):
        a = sorted(intervals)
        heap = []
        ans = {}
        i = 0
        for x in sorted(set(queries)):
            while i < len(a) and a[i][0] <= x:
                l, r = a[i]
                heappush(heap, (r - l + 1, r))
                i += 1
            while heap and heap[0][1] < x:
                heappop(heap)
            ans[x] = heap[0][0] if heap else -1
        return [ans[x] for x in queries]
