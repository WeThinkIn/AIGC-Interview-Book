from collections import Counter


class Solution:
    def findLucky(self, arr):
        return max((x for x, k in Counter(arr).items() if x == k), default=-1)
