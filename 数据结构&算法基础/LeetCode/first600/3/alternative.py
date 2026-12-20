class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        last = {}
        left = best = 0
        for right, char in enumerate(s):
            previous = last.get(char, -1)
            if previous >= left:
                left = previous + 1
            last[char] = right
            width = right - left + 1
            if width > best:
                best = width
        return best
