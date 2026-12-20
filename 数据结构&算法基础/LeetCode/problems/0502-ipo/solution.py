from heapq import heappush, heappop, nlargest


class Solution:
    def findMaximizedCapital(self, k, w, profits, capital):
        if max(capital) <= w:
            return w + sum(nlargest(k, profits))
        projects = sorted(zip(capital, profits))
        available = []
        pos = 0
        for _ in range(min(k, len(projects))):
            while pos < len(projects) and projects[pos][0] <= w:
                heappush(available, -projects[pos][1])
                pos += 1
            if not available or not available[0]:
                break
            w -= heappop(available)
        return w
