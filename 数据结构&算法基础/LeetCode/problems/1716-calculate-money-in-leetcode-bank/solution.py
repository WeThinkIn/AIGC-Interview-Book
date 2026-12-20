class Solution:
    def totalMoney(self, n):
        weeks, days = divmod(n, 7)
        return (
            weeks * 28
            + 7 * weeks * (weeks - 1) // 2
            + days * (2 * weeks + days + 1) // 2
        )
