class Solution:
    def vowelStrings(self, words, left, right):
        return sum(
            words[i][0] in "aeiou" and words[i][-1] in "aeiou"
            for i in range(left, right + 1)
        )
