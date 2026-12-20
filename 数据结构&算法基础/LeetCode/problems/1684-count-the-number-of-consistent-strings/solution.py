class Solution:
    def countConsistentStrings(self, allowed, words):
        letters = set(allowed)
        return sum(letters.issuperset(w) for w in words)
