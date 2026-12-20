class Solution:
    def minimizeTheDifference(self, mat, target):
        sums = 1
        for row in mat:
            nxt = 0
            for x in set(row):
                nxt |= sums << x
            sums = nxt
        lower = sums & ((1 << (target + 1)) - 1)
        upper = sums >> target
        if not upper:
            return target + 1 - lower.bit_length()
        d = (upper & -upper).bit_length() - 1
        return min(d, target + 1 - lower.bit_length()) if lower else d
