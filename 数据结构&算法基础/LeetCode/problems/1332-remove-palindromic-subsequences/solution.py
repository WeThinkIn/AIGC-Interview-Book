class Solution:
    def removePalindromeSub(self, s):
        return 1 if s == s[::-1] else 2
