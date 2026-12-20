class Solution:
    def beautySum(self, s):
        ans = 0
        for i in range(len(s)):
            freq = {}
            counts = [0] * (len(s) + 1)
            high = low = 0
            for j in range(i, len(s)):
                c = s[j]
                old = freq.get(c, 0)
                freq[c] = old + 1
                counts[old + 1] += 1
                if old == 0:
                    low = 1
                else:
                    counts[old] -= 1
                    if old == low and not counts[old]:
                        low += 1
                if old == high:
                    high += 1
                ans += high - low
        return ans
