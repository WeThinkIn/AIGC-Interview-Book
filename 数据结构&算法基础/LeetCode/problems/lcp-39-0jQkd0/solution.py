from collections import Counter
from itertools import chain


class Solution:
    def minimumSwitchingTimes(self, source, target):
        have = Counter(chain.from_iterable(source))
        need = Counter(chain.from_iterable(target))
        return sum((need - have).values())
