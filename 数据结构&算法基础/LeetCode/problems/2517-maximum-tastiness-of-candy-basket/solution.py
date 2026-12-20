class Solution:
    def maximumTastiness(self, price, k):
        price.sort()
        lo = 0
        hi = (price[-1] - price[0]) // (k - 1)
        while lo < hi:
            gap = (lo + hi + 1) // 2
            count = 1
            last = price[0]
            for x in price:
                if x - last >= gap:
                    count += 1
                    last = x
                    if count == k:
                        break
            if count >= k:
                lo = gap
            else:
                hi = gap - 1
        return lo
