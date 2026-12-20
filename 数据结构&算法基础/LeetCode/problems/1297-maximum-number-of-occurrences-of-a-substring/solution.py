from collections import Counter


class Solution:
    def maxFreq(self, s, maxLetters, minSize, maxSize):
        freq = Counter()
        for i in range(len(s) - minSize + 1):
            w = s[i : i + minSize]
            if len(set(w)) <= maxLetters:
                freq[w] += 1
        return max(freq.values(), default=0)
