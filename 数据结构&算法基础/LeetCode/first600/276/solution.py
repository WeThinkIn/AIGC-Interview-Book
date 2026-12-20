class Solution:
    def numWays(self, n, k):
        if n == 0:
            return 0
        diff, same = k, 0
        for _ in range(1, n):
            same, diff = diff, (same + diff) * (k - 1)
        return same + diff
