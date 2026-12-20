from collections import Counter


class Solution:
    def countAnagrams(self, s):
        mod = 1000000007
        length = product = 1
        denominator = 1
        counts = Counter()
        for c in s:
            if c == " ":
                counts.clear()
                length = 1
            else:
                counts[c] += 1
                product = product * length % mod
                denominator = denominator * counts[c] % mod
                length += 1
        return product * pow(denominator, mod - 2, mod) % mod
