from functools import cache


class Solution:
    def countArrangement(self, n):
        allowed = [
            sum(1 << (x - 1) for x in range(1, n + 1) if x % i == 0 or i % x == 0)
            for i in range(1, n + 1)
        ]
        allowed.sort(key=int.bit_count)

        @cache
        def visit(used):
            if used == (1 << n) - 1:
                return 1
            choices = allowed[used.bit_count()] & ~used
            total = 0
            while choices:
                bit = choices & -choices
                total += visit(used | bit)
                choices ^= bit
            return total

        return visit(0)
