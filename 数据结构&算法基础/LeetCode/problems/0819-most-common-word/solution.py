import re
from collections import Counter


class Solution:
    def mostCommonWord(self, paragraph, banned):
        skip = set(banned)
        counts = Counter(
            w for w in re.findall("[a-z]+", paragraph.lower()) if w not in skip
        )
        return max(counts, key=counts.get)
