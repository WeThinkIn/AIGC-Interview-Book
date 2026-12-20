class Solution:
    def maxSumDivThree(self, nums):
        total = 0
        a = b = c = d = float("inf")
        for x in nums:
            total += x
            if x % 3 == 1:
                if x < a:
                    a, b = x, a
                elif x < b:
                    b = x
            elif x % 3 == 2:
                if x < c:
                    c, d = x, c
                elif x < d:
                    d = x
        if total % 3 == 1:
            return total - min(a, c + d)
        if total % 3 == 2:
            return total - min(c, a + b)
        return total
