from collections import Counter


class Solution:
    def countPairs(self, nums, low, high):
        freq = Counter(nums)
        a, b = low, high + 1
        result = 0
        while b:
            if b & 1:
                result += sum(c * freq[x ^ (b - 1)] for x, c in freq.items())
            if a & 1:
                result -= sum(c * freq[x ^ (a - 1)] for x, c in freq.items())
            nxt = Counter()
            for x, c in freq.items():
                nxt[x >> 1] += c
            a >>= 1
            b >>= 1
            freq = nxt
        return result // 2
