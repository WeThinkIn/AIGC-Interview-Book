from math import isqrt


class Solution:
    def maximumGroups(self, grades):
        return (isqrt(8 * len(grades) + 1) - 1) // 2
