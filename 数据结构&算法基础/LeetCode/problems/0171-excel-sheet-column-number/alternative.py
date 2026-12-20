class Solution:
    def titleToNumber(self, columnTitle):
        ans = 0
        for value in columnTitle.encode("ascii"):
            ans = 26 * ans + (value - 64)
        return ans
