class Solution:
    def smallestGoodBase(self, n):
        target = int(n)
        for power in range(target.bit_length() - 1, 1, -1):
            lo = 2
            hi = 1 << ((target.bit_length() + power - 1) // power)
            while lo <= hi:
                base = (lo + hi) // 2
                value = (base ** (power + 1) - 1) // (base - 1)
                if value == target:
                    return str(base)
                if value < target:
                    lo = base + 1
                else:
                    hi = base - 1
        return str(target - 1)
