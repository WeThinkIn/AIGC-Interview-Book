from math import comb


class Solution:
    def numberOfSets(self, n, k):
        return comb(n + k - 1, 2 * k) % 1000000007
