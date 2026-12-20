class Solution:
    def isInterleave(self, s1, s2, s3):
        if len(s1) + len(s2) != len(s3):
            return False
        if len(s1) > len(s2):
            s1, s2 = s2, s1
        n = len(s1)
        a, b = {}, {}
        for i, c in enumerate(s1):
            a[c] = a.get(c, 0) | (1 << i)
        for j, c in enumerate(reversed(s2)):
            b[c] = b.get(c, 0) | (1 << j)
        mask = 1
        for k, c in enumerate(s3):
            shift = len(s2) - 1 - k
            bits = b.get(c, 0)
            mask = ((mask & a.get(c, 0)) << 1) | (
                mask & ((bits >> shift) if shift >= 0 else (bits << -shift))
            )
            if not mask:
                return False
        return bool(mask & (1 << n))
