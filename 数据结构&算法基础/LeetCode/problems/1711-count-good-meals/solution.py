from collections import Counter


class Solution:
    def countPairs(self, deliciousness):
        counts = Counter(deliciousness)
        ans = 0
        for x, f in counts.items():
            if x and x & (x - 1) == 0:
                ans += f * (f - 1) // 2
            p = 1 << ((2 * x).bit_length())
            while p <= 1 << 21:
                ans += f * counts.get(p - x, 0)
                p <<= 1
        return ans % 1000000007
