from math import isqrt


class Solution:
    def countLatticePoints(self, circles):
        rows = {}
        for x, y, r in circles:
            for d in range(-r, r + 1):
                h = isqrt(r * r - d * d)
                mask = ((1 << (2 * h + 1)) - 1) << (x - h)
                rows[y + d] = rows.get(y + d, 0) | mask
        return sum(row.bit_count() for row in rows.values())
