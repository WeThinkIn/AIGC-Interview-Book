from collections import Counter


class Solution:
    def rearrangeCharacters(self, s, target):
        available = Counter(s)
        return min(available[c] // v for c, v in Counter(target).items())
