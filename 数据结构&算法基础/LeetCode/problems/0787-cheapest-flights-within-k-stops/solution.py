class Solution:
    def findCheapestPrice(self, n, flights, src, dst, k):
        inf = float("inf")
        cost = [inf] * n
        cost[src] = 0
        for _ in range(k + 1):
            nxt = cost.copy()
            improved = False
            for u, v, price in flights:
                fee = cost[u] + price
                if fee < nxt[v]:
                    nxt[v] = fee
                    improved = True
            if not improved:
                break
            cost = nxt
        return -1 if cost[dst] == inf else cost[dst]
