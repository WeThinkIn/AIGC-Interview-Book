class Solution:
    def getLongestSubsequence(self, words, groups):
        out = []
        prev = None
        for word, g in zip(words, groups):
            if g != prev:
                out.append(word)
                prev = g
        return out
