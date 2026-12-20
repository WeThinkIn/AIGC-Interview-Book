from math import factorial


class Solution:
    def getPermutation(self, n: int, k: int) -> str:
        digits = list("123456789"[:n])
        size = factorial(n)
        k -= 1
        result = []
        while digits:
            size //= len(digits)
            pos, k = divmod(k, size)
            result.append(digits.pop(pos))
        return "".join(result)
