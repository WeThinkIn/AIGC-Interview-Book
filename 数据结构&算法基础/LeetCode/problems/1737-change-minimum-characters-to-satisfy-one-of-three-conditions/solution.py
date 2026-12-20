from collections import Counter


class Solution:
    def minCharacters(self, a, b):
        ca, cb = Counter(a), Counter(b)
        m, n = len(a), len(b)
        ans = m + n - max((ca + cb).values())
        left = right = 0
        for x in "abcdefghijklmnopqrstuvwxy":
            left += ca[x]
            right += cb[x]
            ans = min(ans, m - left + right, n - right + left)
        return ans
