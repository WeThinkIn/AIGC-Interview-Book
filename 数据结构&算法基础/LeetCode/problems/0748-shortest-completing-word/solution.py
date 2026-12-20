from collections import Counter


class Solution:
    def shortestCompletingWord(self, licensePlate, words):
        need = Counter(c for c in licensePlate.lower() if c.isalpha())
        best = None
        for word in words:
            if best is not None and len(word) >= len(best):
                continue
            if all(word.count(c) >= k for c, k in need.items()):
                best = word
        return best
