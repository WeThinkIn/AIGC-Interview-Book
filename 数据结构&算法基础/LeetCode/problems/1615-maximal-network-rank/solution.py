from heapq import nlargest


class Solution:
    def maximalNetworkRank(self, n, roads):
        deg = [0] * n
        for u, v in roads:
            deg[u] += 1
            deg[v] += 1
        b, a = nlargest(2, deg)
        edges = sum(deg[u] + deg[v] == a + b for u, v in roads)
        count = deg.count(b)
        pairs = count * (count - 1) // 2 if a == b else count * deg.count(a)
        return a + b - int(edges == pairs)
