class Solution:
    def longestPalindrome(self, s):
        start = best = i = 0
        n = len(s)
        while i < n:
            left = i
            i += 1
            while i < n and s[i] == s[left]:
                i += 1
            right = i
            while left and right < n and s[left - 1] == s[right]:
                left -= 1
                right += 1
            if right - left > best:
                start = left
                best = right - left
        return s[start : start + best]
