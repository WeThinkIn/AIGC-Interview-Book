class Solution:
    def smallestValue(self, n):
        while True:
            x = n
            d = 2
            total = 0
            while d * d <= x:
                while x % d == 0:
                    total += d
                    x //= d
                d = 3 if d == 2 else d + 2
            if x > 1:
                total += x
            if total == n:
                return n
            n = total
