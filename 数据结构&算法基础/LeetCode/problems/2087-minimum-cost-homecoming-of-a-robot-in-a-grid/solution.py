class Solution:
    def minCost(self, startPos, homePos, rowCosts, colCosts):
        def travel(a, b, cost):
            step = 1 if b > a else -1
            return sum(cost[i] for i in range(a + step, b + step, step))

        return travel(startPos[0], homePos[0], rowCosts) + travel(
            startPos[1], homePos[1], colCosts
        )
