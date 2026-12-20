class Solution:
    def tallestBillboard(self, rods):
        dp = {0: 0}
        for rod in rods:
            nxt = dp.copy()
            for d, h in dp.items():
                a = d + rod
                if h > nxt.get(a, -1):
                    nxt[a] = h
                b = abs(d - rod)
                lower = h + min(d, rod)
                if lower > nxt.get(b, -1):
                    nxt[b] = lower
            dp = nxt
        return dp[0]
