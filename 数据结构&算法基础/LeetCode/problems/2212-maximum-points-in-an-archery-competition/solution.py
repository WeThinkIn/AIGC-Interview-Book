class Solution:
    def maximumBobPoints(self, numArrows, aliceArrows):
        cost = [numArrows + 1] * 67
        plans = [0] * 67
        cost[0] = 0
        top = 0
        for i in range(1, 12):
            price = aliceArrows[i] + 1
            for score in range(top, -1, -1):
                if cost[score] + price < cost[score + i]:
                    cost[score + i] = cost[score] + price
                    plans[score + i] = plans[score] | (1 << i)
            top += i
        best = next(s for s in range(66, -1, -1) if cost[s] <= numArrows)
        mask = plans[best]
        ans = [(aliceArrows[i] + 1) if mask >> i & 1 else 0 for i in range(12)]
        ans[0] = numArrows - cost[best]
        return ans
