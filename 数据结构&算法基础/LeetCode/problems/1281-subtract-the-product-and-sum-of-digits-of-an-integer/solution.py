class Solution:
    def subtractProductAndSum(self, n):
        prod = 1
        total = 0
        while n:
            n, d = divmod(n, 10)
            prod *= d
            total += d
        return prod - total
