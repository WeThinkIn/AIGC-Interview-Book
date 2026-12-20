class Solution:
    def reversePrefix(self, word, ch):
        i = word.find(ch)
        if i < 0:
            return word
        return word[i::-1] + word[i + 1 :]
