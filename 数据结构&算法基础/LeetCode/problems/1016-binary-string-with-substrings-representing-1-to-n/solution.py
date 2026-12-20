class Solution:
    def queryString(self, s, n):
        d = n.bit_length()
        if n - (1 << (d - 1)) + 1 > len(s) - d + 1:
            return False
        if n // 2 > 2 * len(s):
            return False
        for i in range(n, n // 2, -1):
            if format(i, "b") not in s:
                return False
        return True
