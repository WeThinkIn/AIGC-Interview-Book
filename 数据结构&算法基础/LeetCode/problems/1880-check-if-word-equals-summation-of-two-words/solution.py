class Solution:
    def isSumEqual(self, firstWord, secondWord, targetWord):
        def value(s):
            v = 0
            for c in s:
                v = 10 * v + ord(c) - 97
            return v

        return value(firstWord) + value(secondWord) == value(targetWord)
