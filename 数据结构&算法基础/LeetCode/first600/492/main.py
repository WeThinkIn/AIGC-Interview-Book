from math import isqrt


class Solution:
    def constructRectangle(self, area):
        w = isqrt(area)
        while area % w:
            w -= 1
        return [area // w, w]
