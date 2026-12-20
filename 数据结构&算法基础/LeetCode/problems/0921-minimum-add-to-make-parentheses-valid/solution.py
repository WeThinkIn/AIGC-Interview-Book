class Solution:
    def minAddToMakeValid(self, s):
        opens = missing = 0
        for c in s:
            if c == "(":
                opens += 1
            elif opens:
                opens -= 1
            else:
                missing += 1
        return missing + opens
