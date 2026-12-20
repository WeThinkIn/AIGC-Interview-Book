from collections import Counter


class Solution:
    def longestPalindrome(self, s):
        odd = sum(v & 1 for v in Counter(s).values())
        return len(s) - max(0, odd - 1)
