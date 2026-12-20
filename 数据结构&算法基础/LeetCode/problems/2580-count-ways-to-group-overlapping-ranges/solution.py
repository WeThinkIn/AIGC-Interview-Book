class Solution:
    def countWays(self, ranges):
        ranges.sort()
        end = -1
        parts = 0
        for l, r in ranges:
            if l > end:
                parts += 1
            if r > end:
                end = r
        return pow(2, parts, 1000000007)
