class Solution:
    def inventoryManagement(self, stock):
        lo, hi = 0, len(stock) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if stock[mid] < stock[hi]:
                hi = mid
            elif stock[mid] > stock[hi]:
                lo = mid + 1
            else:
                hi -= 1
        return stock[lo]
