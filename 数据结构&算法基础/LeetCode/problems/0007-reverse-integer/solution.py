class Solution:
    def reverse(self, x: int) -> int:
        positive = x >= 0
        if positive:
            x = -x
        value = 0
        last = 7 if positive else 8
        while x:
            q, digit = divmod(x, -10)
            if value < -214748364 or (value == -214748364 and digit < -last):
                return 0
            value = value * 10 + digit
            x = -q
        return -value if positive else value
