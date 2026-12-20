class Solution:
    def maxProfit(self, k, prices):
        if k == 0 or not prices:
            return 0
        n = len(prices)
        if k >= n // 2:
            return sum(max(0, prices[i] - prices[i - 1]) for i in range(1, n))
        cash = [0] * (k + 1)
        hold = [-prices[0]] * (k + 1)
        for p in prices:
            for j in range(1, k + 1):
                if cash[j - 1] - p > hold[j]:
                    hold[j] = cash[j - 1] - p
                if hold[j] + p > cash[j]:
                    cash[j] = hold[j] + p
        return cash[k]
