from math import comb


class Solution:
    def paintingPlan(self, n, k):
        if k == n * n:
            return 1
        total = 0
        for rows in range(n):
            rest = k - n * rows
            if rest < 0:
                break
            cols, extra = divmod(rest, n - rows)
            if not extra:
                total += comb(n, rows) * comb(n, cols)
        return total
