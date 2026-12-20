from bisect import bisect_right


class Solution:
    def maximumBeauty(self, items, queries):
        prices = []
        maxima = [0]
        for p, b in sorted(items):
            if b > maxima[-1]:
                prices.append(p)
                maxima.append(b)
        return [maxima[bisect_right(prices, q)] for q in queries]
