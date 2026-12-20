class Solution:
    def fairCandySwap(self, aliceSizes, bobSizes):
        delta = (sum(aliceSizes) - sum(bobSizes)) // 2
        owned = set(bobSizes)
        for x in aliceSizes:
            if x - delta in owned:
                return [x, x - delta]
