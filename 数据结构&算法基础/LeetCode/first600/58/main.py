class Solution:
    def lengthOfLastWord(self, s: str) -> int:
        end = len(s)
        while end and s[end - 1] == " ":
            end -= 1
        i = end
        while i and s[i - 1] != " ":
            i -= 1
        return end - i
