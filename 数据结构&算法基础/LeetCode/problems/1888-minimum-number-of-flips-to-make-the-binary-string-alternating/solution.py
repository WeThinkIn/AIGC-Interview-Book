class Solution:
    def minFlips(self, s):
        n = len(s)
        diff = sum((c == "1") != (i % 2) for i, c in enumerate(s))
        ans = min(diff, n - diff)
        if n % 2 == 0:
            return ans
        for i, c in enumerate(s):
            diff += 1 - 2 * ((c == "1") != (i % 2))
            ans = min(ans, diff, n - diff)
        return ans
