class Solution:
    def getKth(self, lo, hi, k):
        memo = {1: 0}

        def power(v):
            x = v
            path = []
            while x not in memo:
                path.append(x)
                x = x // 2 if x % 2 == 0 else 3 * x + 1
            p = memo[x]
            for y in reversed(path):
                p += 1
                memo[y] = p
            return memo[v]

        return sorted(range(lo, hi + 1), key=power)[k - 1]
