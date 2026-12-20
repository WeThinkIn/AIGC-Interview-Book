class Solution:
    def minimumLengthEncoding(self, words):
        needed = set(words)
        for word in words:
            for i in range(1, len(word)):
                needed.discard(word[i:])
        return sum(len(word) + 1 for word in needed)
