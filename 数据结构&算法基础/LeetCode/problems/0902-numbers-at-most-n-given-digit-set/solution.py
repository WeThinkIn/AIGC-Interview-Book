from bisect import bisect_left


class Solution:
    def atMostNGivenDigitSet(self, digits, n):
        s = str(n)
        k = len(digits)
        count = sum(k**i for i in range(1, len(s)))
        for i, c in enumerate(s):
            j = bisect_left(digits, c)
            count += j * k ** (len(s) - 1 - i)
            if j == k or digits[j] != c:
                return count
        return count + 1
