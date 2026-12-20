class Solution:
    def longestPrefix(self, s):
        p = [0] * len(s)
        j = 0
        for i in range(1, len(s)):
            while j and s[i] != s[j]:
                j = p[j - 1]
            if s[i] == s[j]:
                j += 1
            p[i] = j
        return s[:j]
