from math import isqrt


class Solution:
    def getFactors(self, n):
        ans = []
        path = []

        def split(x, start):
            for f in range(start, isqrt(x) + 1):
                if x % f:
                    continue
                path.append(f)
                ans.append(path + [x // f])
                split(x // f, f)
                path.pop()

        split(n, 2)
        return ans
