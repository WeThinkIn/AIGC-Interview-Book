class Solution:
    def maxProfit(self, inventory, orders):
        levels = sorted(inventory, reverse=True) + [0]
        total = 0
        for i in range(1, len(levels)):
            top, lower = levels[i - 1], levels[i]
            take = min(orders, (top - lower) * i)
            q, r = divmod(take, i)
            total += i * q * (2 * top - q + 1) // 2 + r * (top - q)
            orders -= take
            if not orders:
                break
        return total % 1000000007
