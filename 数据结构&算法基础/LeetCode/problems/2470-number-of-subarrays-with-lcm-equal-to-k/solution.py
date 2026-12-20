from math import lcm


class Solution:
    def subarrayLCM(self, nums, k):
        dp = {}
        total = 0
        for x in nums:
            if k % x:
                dp = {}
                continue
            nxt = {x: 1}
            for y, count in dp.items():
                v = lcm(x, y)
                nxt[v] = nxt.get(v, 0) + count
            dp = nxt
            total += dp.get(k, 0)
        return total
