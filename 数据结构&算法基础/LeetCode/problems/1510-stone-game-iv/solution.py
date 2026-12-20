from math import isqrt


class Solution:
    def winnerSquareGame(self, n):
        win = bytearray(n + 1)
        for i in range(n):
            if not win[i]:
                for j in range(1, isqrt(n - i) + 1):
                    win[i + j * j] = 1
        return bool(win[n])
