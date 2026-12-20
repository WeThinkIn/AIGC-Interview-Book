from collections import Counter


class Solution:
    def findRepeatedDnaSequences(self, s):
        counts = Counter(s[i : i + 10] for i in range(len(s) - 9))
        return [word for word, count in counts.items() if count > 1]
