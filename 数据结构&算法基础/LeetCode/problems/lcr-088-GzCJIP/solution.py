class Solution:
    def minCostClimbingStairs(self, cost):
        prev, cur = 0, 0
        for x in cost:
            prev, cur = cur, min(prev, cur) + x
        return min(prev, cur)
