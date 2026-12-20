import re


class Solution:
    def countValidWords(self, sentence):
        valid = re.compile(r"(?:[a-z]+(?:-[a-z]+)?)?[!.,]?")
        return sum(valid.fullmatch(word) is not None for word in sentence.split())
