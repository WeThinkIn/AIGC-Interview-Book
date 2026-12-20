from collections import Counter


class Solution:
    def uniqueOccurrences(self, arr):
        freq = Counter(arr)
        return len(set(freq.values())) == len(freq)
