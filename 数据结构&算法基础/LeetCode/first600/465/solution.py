from collections import defaultdict


class Solution:
    def minTransfers(self, transactions):
        balance = defaultdict(int)
        for x, y, w in transactions:
            balance[x] -= w
            balance[y] += w
        debt = [v for v in balance.values() if v]
        m = len(debt)
        totals = [0] * (1 << m)
        groups = [0] * (1 << m)
        for mask in range(1, 1 << m):
            bit = mask & -mask
            totals[mask] = totals[mask ^ bit] + debt[bit.bit_length() - 1]
            bits = mask
            best = 0
            while bits:
                bit = bits & -bits
                best = max(best, groups[mask ^ bit])
                bits -= bit
            groups[mask] = best + (totals[mask] == 0)
        return m - groups[-1]
