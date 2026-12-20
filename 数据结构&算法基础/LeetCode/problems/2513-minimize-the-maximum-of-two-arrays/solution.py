from math import lcm


class Solution:
    def minimizeSet(self, divisor1, divisor2, uniqueCnt1, uniqueCnt2):
        def bound(k, d):
            return k + (k - 1) // (d - 1)

        return max(
            bound(uniqueCnt1, divisor1),
            bound(uniqueCnt2, divisor2),
            bound(uniqueCnt1 + uniqueCnt2, lcm(divisor1, divisor2)),
        )
