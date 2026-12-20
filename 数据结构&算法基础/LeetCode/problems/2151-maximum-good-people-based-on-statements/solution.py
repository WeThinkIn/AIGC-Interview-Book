class Solution:
    def maximumGood(self, statements):
        n = len(statements)
        good = [1 << i for i in range(n)]
        bad = [0] * n
        for i, row in enumerate(statements):
            for j, value in enumerate(row):
                if value == 1:
                    good[i] |= 1 << j
                if value == 0:
                    bad[i] |= 1 << j
        for k in range(n):
            for i in range(n):
                if good[i] >> k & 1:
                    good[i] |= good[k]
                    bad[i] |= bad[k]
        best = 0

        def solve(yes, no, free):
            nonlocal best
            if (yes | free).bit_count() <= best:
                return
            if not free:
                best = yes.bit_count()
                return
            bit = free & -free
            i = bit.bit_length() - 1
            pos = yes | good[i]
            neg = no | bad[i]
            if not pos & neg:
                solve(pos, neg, free & ~(pos | neg))
            solve(yes, no | bit, free ^ bit)

        solve(0, 0, (1 << n) - 1)
        return best
