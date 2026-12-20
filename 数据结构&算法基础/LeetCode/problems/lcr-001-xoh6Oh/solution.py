class Solution:
    def divide(self, dividend: int, divisor: int) -> int:
        if dividend == -2147483648 and divisor == -1:
            return 2147483647
        negative = (dividend < 0) != (divisor < 0)
        a = dividend if dividend < 0 else -dividend
        b = divisor if divisor < 0 else -divisor
        if a > b:
            return 0
        step, add = b, -1
        while step >= -1073741824 and step + step >= a:
            step += step
            add += add
        quotient = 0
        while True:
            if step >= a:
                a -= step
                quotient += add
            if add == -1:
                break
            step >>= 1
            add >>= 1
        return quotient if negative else -quotient
