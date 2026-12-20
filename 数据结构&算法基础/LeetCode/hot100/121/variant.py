class Solution:
    def maxProfit(self, prices):
        high = prices[-1]
        profit = 0
        for i in range(len(prices) - 2, -1, -1):
            x = prices[i]
            if x > high:
                high = x
            elif high - x > profit:
                profit = high - x
        return profit
