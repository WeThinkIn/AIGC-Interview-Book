class Solution:
    def isPrefixOfWord(self, sentence, searchWord):
        return next(
            (i for i, w in enumerate(sentence.split(), 1) if w.startswith(searchWord)),
            -1,
        )
