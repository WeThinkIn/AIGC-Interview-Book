from string import punctuation, whitespace


class Solution:
    def isPalindrome(self, s):
        clean = s.translate(str.maketrans("", "", punctuation + whitespace)).lower()
        return clean == clean[::-1]
