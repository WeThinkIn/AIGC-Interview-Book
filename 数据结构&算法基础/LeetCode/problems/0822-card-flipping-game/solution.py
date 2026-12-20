from itertools import chain


class Solution:
    def flipgame(self, fronts, backs):
        blocked = {x for x, y in zip(fronts, backs) if x == y}
        return min((x for x in chain(fronts, backs) if x not in blocked), default=0)
