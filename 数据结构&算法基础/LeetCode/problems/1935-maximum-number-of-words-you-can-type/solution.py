class Solution:
    def canBeTypedWords(self, text, brokenLetters):
        broken = set(brokenLetters)
        return sum(broken.isdisjoint(w) for w in text.split())
