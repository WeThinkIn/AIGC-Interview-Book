class Solution:
    def makeStringSorted(self, s):
        mod = 1000000007
        inv = [0, 1]
        for i in range(2, len(s) + 1):
            inv.append(mod - mod // i * inv[mod % i] % mod)
        counts = [0] * 26
        ways = 1
        ans = 0
        for length, c in enumerate(reversed(s), 1):
            v = ord(c) - 97
            counts[v] += 1
            base = ways * inv[counts[v]] % mod
            ans = (ans + base * sum(counts[:v])) % mod
            ways = base * length % mod
        return ans
