class Solution:
    def maximumRemovals(self, s, p, removable):
        n = len(removable)
        when = [n + 1] * len(s)
        for i, p0 in enumerate(removable, 1):
            when[p0] = i

        def ok(k):
            j = 0
            for i, c in enumerate(s):
                if when[i] > k and c == p[j]:
                    j += 1
                    if j == len(p):
                        return True
            return False

        lo, hi = 0, n
        while lo < hi:
            k = (lo + hi + 1) // 2
            if ok(k):
                lo = k
            else:
                hi = k - 1
        return lo
