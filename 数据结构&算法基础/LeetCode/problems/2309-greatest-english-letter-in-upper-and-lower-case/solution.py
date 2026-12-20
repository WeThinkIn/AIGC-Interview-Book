from string import ascii_uppercase


class Solution:
    def greatestLetter(self, s):
        present = set(s)
        for ch in reversed(ascii_uppercase):
            if ch in present and ch.lower() in present:
                return ch
        return ""
