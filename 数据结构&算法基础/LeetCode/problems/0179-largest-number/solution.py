from functools import cmp_to_key


class Solution:
    def largestNumber(self, nums):
        def order(a, b):
            ab, ba = a + b, b + a
            return (ab < ba) - (ab > ba)

        parts = sorted(map(str, nums), key=cmp_to_key(order))
        return "0" if parts[0] == "0" else "".join(parts)
