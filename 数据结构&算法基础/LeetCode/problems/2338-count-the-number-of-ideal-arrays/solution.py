from math import comb, isqrt


class Solution:
    def idealArrays(self, n, maxValue):
        mod = 1000000007
        spf = list(range(maxValue + 1))
        for p in range(2, isqrt(maxValue) + 1):
            if spf[p] == p:
                for j in range(p * p, maxValue + 1, p):
                    if spf[j] == j:
                        spf[j] = p
        ways = [comb(n - 1 + i, i) % mod for i in range(maxValue.bit_length())]
        count = [1] * (maxValue + 1)
        ans = 1
        for x in range(2, maxValue + 1):
            p = spf[x]
            rem = x
            e = 0
            while rem % p == 0:
                rem //= p
                e += 1
            count[x] = count[rem] * ways[e] % mod
            ans += count[x]
        return ans % mod
