class Solution:
    def reverseWords(self, s):
        return " ".join(s[::-1].split(" ")[::-1])
