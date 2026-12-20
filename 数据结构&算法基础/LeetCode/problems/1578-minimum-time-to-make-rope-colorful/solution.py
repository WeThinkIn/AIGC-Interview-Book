class Solution:
    def minCost(self, colors, neededTime):
        last = None
        keep = ans = 0
        for c, x in zip(colors, neededTime):
            if last == c:
                ans += min(keep, x)
                keep = max(keep, x)
            else:
                keep = x
            last = c
        return ans
