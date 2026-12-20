class Solution:
    def longestPalindrome(self, s):
        odd = sum(s.count(c) % 2 for c in set(s))
        return len(s) - odd + bool(odd)
