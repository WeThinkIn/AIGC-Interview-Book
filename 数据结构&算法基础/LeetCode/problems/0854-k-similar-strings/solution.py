from functools import cache


class Solution:
    def kSimilarity(self, s1, s2):
        @cache
        def swaps(s):
            if s == s2:
                return 0
            i = next(i for i, c in enumerate(s) if c != s2[i])
            answer = len(s)
            for j in range(i + 1, len(s)):
                if s[j] == s2[i] and s[j] != s2[j]:
                    new = s[:i] + s[j] + s[i + 1 : j] + s[i] + s[j + 1 :]
                    v = 1 + swaps(new)
                    if s[i] == s2[j]:
                        return v
                    answer = min(answer, v)
            return answer

        return swaps(s1)
