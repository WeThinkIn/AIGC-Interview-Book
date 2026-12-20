class Solution:
    def maxRepeating(self, sequence, word):
        m = len(word)
        ends = [0] * m
        best = 0
        for i in range(len(sequence) - m + 1):
            k = i % m
            if sequence.startswith(word, i):
                ends[k] += 1
                best = max(best, ends[k])
            else:
                ends[k] = 0
        return best
