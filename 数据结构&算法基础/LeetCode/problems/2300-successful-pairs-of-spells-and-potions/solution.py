from bisect import bisect_left


class Solution:
    def successfulPairs(self, spells, potions, success):
        potions.sort()
        n = len(potions)
        return [n - bisect_left(potions, (success + x - 1) // x) for x in spells]
