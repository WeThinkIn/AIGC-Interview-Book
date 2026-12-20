class Solution:
    def minimumLines(self, stockPrices):
        stockPrices.sort()
        n = len(stockPrices)
        if n < 2:
            return 0
        segments = 1
        x, y = stockPrices[0]
        dx, dy = stockPrices[1][0] - x, stockPrices[1][1] - y
        for i in range(2, n):
            x, y = stockPrices[i - 1]
            u, v = stockPrices[i]
            if dx * (v - y) != dy * (u - x):
                segments += 1
            dx, dy = u - x, v - y
        return segments
