from itertools import accumulate


class Solution:
    def canEat(self, candiesCount, queries):
        s = list(accumulate(candiesCount, initial=0))
        return [day < s[t + 1] and (day + 1) * cap > s[t] for t, day, cap in queries]
