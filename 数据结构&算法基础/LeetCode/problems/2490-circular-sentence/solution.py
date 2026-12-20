class Solution:
    def isCircularSentence(self, sentence):
        if sentence[0] != sentence[-1]:
            return False
        return all(
            sentence[i - 1] == sentence[i + 1]
            for i, c in enumerate(sentence)
            if c == " "
        )
