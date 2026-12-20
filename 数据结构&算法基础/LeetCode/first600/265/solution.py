class Solution:
    def minCostII(self, costs):
        a = b = 0
        idx = -1
        for row in costs:
            u = v = float("inf")
            winner = -1
            for i, x in enumerate(row):
                t = x + (b if i == idx else a)
                if t < u:
                    u, v = t, u
                    winner = i
                elif t < v:
                    v = t
            a, b, idx = u, v, winner
        return a
