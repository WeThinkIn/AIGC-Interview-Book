from collections import Counter


class Solution:
    def digitCount(self, num):
        freq = Counter(num)
        return all(freq[str(i)] == int(c) for i, c in enumerate(num))
