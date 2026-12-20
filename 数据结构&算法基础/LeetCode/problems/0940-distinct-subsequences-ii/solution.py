class Solution:
    def distinctSubseqII(self, s):
        mod = 10**9 + 7
        total = 1
        prev = {}
        for c in s:
            old = total
            total = (2 * total - prev.get(c, 0)) % mod
            prev[c] = old
        return (total - 1) % mod
