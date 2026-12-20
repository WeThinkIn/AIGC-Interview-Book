class Solution:
    def stringMatching(self, words):
        ordered = sorted(words, key=len)
        return [
            w
            for i, w in enumerate(ordered)
            if any(w in ordered[j] for j in range(i + 1, len(ordered)))
        ]
