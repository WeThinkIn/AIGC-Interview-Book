class Solution:
    def countVowels(self, word):
        n = len(word)
        return sum((i + 1) * (n - i) for i, c in enumerate(word) if c in "aeiou")
