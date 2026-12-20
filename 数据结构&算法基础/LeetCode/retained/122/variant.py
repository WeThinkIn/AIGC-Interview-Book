class Solution:
    def maxProfit(self, prices):
        i = ans = 0
        end = len(prices) - 1
        while i < end:
            while i < end and prices[i] >= prices[i + 1]:
                i += 1
            floor = prices[i]
            while i < end and prices[i] <= prices[i + 1]:
                i += 1
            ans += prices[i] - floor
        return ans
