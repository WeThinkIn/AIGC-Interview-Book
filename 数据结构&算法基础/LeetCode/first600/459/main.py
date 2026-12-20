class Solution:
    def repeatedSubstringPattern(self, s):
        return (s + s).find(s, 1) < len(s)
