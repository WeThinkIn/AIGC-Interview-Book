class Solution:
    def findOcurrences(self, text, first, second):
        words = text.split()
        return [
            words[i]
            for i in range(2, len(words))
            if words[i - 2] == first and words[i - 1] == second
        ]
