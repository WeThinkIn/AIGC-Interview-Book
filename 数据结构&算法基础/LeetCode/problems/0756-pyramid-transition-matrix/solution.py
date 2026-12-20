from collections import defaultdict
from functools import cache
from itertools import product


class Solution:
    def pyramidTransition(self, bottom, allowed):
        options = defaultdict(list)
        for a, b, c in allowed:
            options[a, b].append(c)

        @cache
        def build(row):
            if len(row) == 1:
                return True
            choices = [options[a, b] for a, b in zip(row, row[1:])]
            if not all(choices):
                return False
            return any(build(above) for above in product(*choices))

        return build(tuple(bottom))
