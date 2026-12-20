from collections import Counter


class Solution:
    def equalFrequency(self, word):
        freq = Counter(word)
        groups = Counter(freq.values())
        if len(groups) == 1:
            return len(freq) == 1 or 1 in groups
        if len(groups) != 2:
            return False
        a, b = sorted(groups)
        return (a == 1 and groups[a] == 1) or (b == a + 1 and groups[b] == 1)
