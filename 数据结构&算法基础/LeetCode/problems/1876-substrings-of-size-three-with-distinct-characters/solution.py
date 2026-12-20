class Solution:
    def countGoodSubstrings(self, s):
        return sum(
            s[i - 2] != s[i - 1] and s[i - 2] != s[i] and s[i - 1] != s[i]
            for i in range(2, len(s))
        )
