class Solution:
    def minimumLength(self, s):
        i, j = 0, len(s) - 1
        while i < j and s[i] == s[j]:
            c = s[i]
            while i <= j and s[i] == c:
                i += 1
            while i <= j and s[j] == c:
                j -= 1
        return max(0, j - i + 1)
