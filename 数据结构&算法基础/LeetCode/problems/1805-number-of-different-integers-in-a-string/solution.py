import re


class Solution:
    def numDifferentIntegers(self, word):
        return len({s.lstrip("0") for s in re.findall(r"[0-9]+", word)})
