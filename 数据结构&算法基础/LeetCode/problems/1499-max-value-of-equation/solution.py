from collections import deque


class Solution:
    def findMaxValueOfEquation(self, points, k):
        q = deque()
        best = -float("inf")
        for x, y in points:
            while q and x - q[0][0] > k:
                q.popleft()
            if q:
                best = max(best, x + y + q[0][1])
            value = y - x
            while q and q[-1][1] <= value:
                q.pop()
            q.append((x, value))
        return best
