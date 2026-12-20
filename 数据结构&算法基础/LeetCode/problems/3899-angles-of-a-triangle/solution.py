from math import acos, degrees


class Solution:
    def internalAngles(self, sides):
        a, b, c = sorted(sides)
        if a + b <= c:
            return []

        def angle(p, q, r):
            return degrees(
                acos(max(-1.0, min(1.0, (q * q + r * r - p * p) / (2 * q * r))))
            )

        return [angle(a, b, c), angle(b, a, c), angle(c, a, b)]
