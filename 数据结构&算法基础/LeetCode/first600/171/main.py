class Solution:
    def titleToNumber(self, columnTitle):
        ans = 0
        for c in columnTitle:
            ans = ans * 26 + ord(c) - 64
        return ans
