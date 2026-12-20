class Solution:
    def countNumbersWithUniqueDigits(self, n):
        if n == 0:
            return 1
        ans, ways = 10, 9
        for size in range(2, min(n, 10) + 1):
            ways *= 11 - size
            ans += ways
        return ans
