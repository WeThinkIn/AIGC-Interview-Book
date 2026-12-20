class Solution:
    def canIWin(self, maxChoosableInteger, desiredTotal):
        n = maxChoosableInteger
        if desiredTotal <= n:
            return True
        total = n * (n + 1) // 2
        if desiredTotal > total:
            return False
        if desiredTotal == total:
            return n % 2 == 1
        if desiredTotal == n + 1:
            return False
        memo = bytearray(1 << n)

        def win(remaining, need):
            saved = memo[remaining]
            if saved:
                return saved == 1
            if remaining.bit_length() >= need:
                memo[remaining] = 1
                return True
            choices = remaining
            while choices:
                value = choices.bit_length()
                bit = 1 << (value - 1)
                if not win(remaining ^ bit, need - value):
                    memo[remaining] = 1
                    return True
                choices ^= bit
            memo[remaining] = 2
            return False

        return win((1 << n) - 1, desiredTotal)
