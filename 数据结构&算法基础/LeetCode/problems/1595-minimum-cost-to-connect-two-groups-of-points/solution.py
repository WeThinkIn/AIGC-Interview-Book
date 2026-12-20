class Solution:
    def connectTwoGroups(self, cost):
        n = len(cost[0])
        size = 1 << n
        inf = 10**9
        dp = [inf] * size
        dp[0] = 0
        for row in cost:
            nxt = [inf] * size
            options = [(1 << j, v) for j, v in enumerate(row)]
            for mask, base in enumerate(dp):
                if base == inf:
                    continue
                for bit, v in options:
                    key = mask | bit
                    if base + v < nxt[key]:
                        nxt[key] = base + v
            dp = nxt
        minimum = list(map(min, zip(*cost)))
        extra = [0] * size
        for mask in range(1, size):
            bit = mask & -mask
            extra[mask] = extra[mask ^ bit] + minimum[bit.bit_length() - 1]
        return min(v + extra[size - 1 - mask] for mask, v in enumerate(dp))
