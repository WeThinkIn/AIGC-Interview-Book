class Solution:
    def maxCount(self, m, n, ops):
        for a, b in ops:
            if a < m:
                m = a
            if b < n:
                n = b
        return m * n
