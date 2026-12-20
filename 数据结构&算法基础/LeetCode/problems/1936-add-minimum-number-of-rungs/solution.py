class Solution:
    def addRungs(self, rungs, dist):
        prev = ans = 0
        for x in rungs:
            ans += (x - prev - 1) // dist
            prev = x
        return ans
