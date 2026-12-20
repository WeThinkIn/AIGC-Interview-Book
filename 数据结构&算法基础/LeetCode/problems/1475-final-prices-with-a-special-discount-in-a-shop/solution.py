class Solution:
    def finalPrices(self, prices):
        out = prices.copy()
        stack = []
        for i, x in enumerate(prices):
            while stack and prices[stack[-1]] >= x:
                j = stack.pop()
                out[j] -= x
            stack.append(i)
        return out
