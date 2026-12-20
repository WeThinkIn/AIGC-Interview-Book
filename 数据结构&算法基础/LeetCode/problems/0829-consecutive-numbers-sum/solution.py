class Solution:
    def consecutiveNumbersSum(self, n):
        while n % 2 == 0:
            n //= 2
        d = 3
        ans = 1
        while d * d <= n:
            power = 1
            while n % d == 0:
                n //= d
                power += 1
            ans *= power
            d += 2
        return ans * 2 if n > 1 else ans
