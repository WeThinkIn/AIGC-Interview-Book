class Solution:
    def defendSpaceCity(self, time, position):
        need = [0] * (max(position) + 1)
        for t, x in zip(time, position):
            need[x] |= 1 << (t - 1)
        limit = 1 << max(time)
        starts = [(mask & ~(mask << 1)).bit_count() for mask in range(limit)]
        single = [m.bit_count() + starts[m] for m in range(limit)]
        pair = [m.bit_count() + starts[m] * 2 for m in range(limit)]
        valid = [(l, r, l | r) for l in range(limit) for r in range(limit) if not l & r]
        inf = 10**9
        dp = [0] + [inf] * (limit - 1)
        for events in need:
            nxt = [inf] * limit
            for left, right, covered in valid:
                cost = dp[left] + pair[right] + single[events & ~covered]
                if cost < nxt[right]:
                    nxt[right] = cost
            dp = nxt
        return dp[0]
