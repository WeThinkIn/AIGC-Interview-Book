from functools import cmp_to_key


class Solution:
    def crackPassword(self, password):
        def compare(a, b):
            x, y = a + b, b + a
            return (x > y) - (x < y)

        return "".join(sorted(map(str, password), key=cmp_to_key(compare)))
