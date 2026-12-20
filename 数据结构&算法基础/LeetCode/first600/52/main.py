class Solution:
    def totalNQueens(self, n: int) -> int:
        mask = (1 << n) - 1

        def count(columns, left, right):
            if columns == mask:
                return 1
            available = mask & ~(columns | left | right)
            total = 0
            while available:
                bit = available & -available
                available ^= bit
                total += count(columns | bit, (left | bit) << 1, (right | bit) >> 1)
            return total

        total = 0
        for col in range(n // 2):
            bit = 1 << col
            total += count(bit, bit << 1, bit >> 1)
        total *= 2
        if n & 1:
            mid = 1 << (n // 2)
            total += count(mid, mid << 1, mid >> 1)
        return total
