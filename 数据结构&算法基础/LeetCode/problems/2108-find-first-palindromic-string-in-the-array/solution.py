class Solution:
    def firstPalindrome(self, words):
        return next((s for s in words if s == s[::-1]), "")
