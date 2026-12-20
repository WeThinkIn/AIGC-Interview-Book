from collections import Counter


class Solution:
    def commonChars(self, words):
        common = Counter(words[0])
        for i in range(1, len(words)):
            common &= Counter(words[i])
            if not common:
                break
        return list(common.elements())
