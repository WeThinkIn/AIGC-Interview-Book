class Solution:
    def maxProfit(self, prices, fee):
        cash = 0
        hold = -prices[0]
        for p in prices:
            cash = max(cash, hold + p - fee)
            hold = max(hold, cash - p)
        return cash
