from bisect import bisect_left


class Solution:
    def guessNumber(self, n):
        return bisect_left(range(n + 1), True, lo=1, key=lambda x: guess(x) <= 0)
