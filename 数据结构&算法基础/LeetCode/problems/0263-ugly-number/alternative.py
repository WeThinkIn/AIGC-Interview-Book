class Solution:
    def isUgly(self, n):
        return n > 0 and (30**30) % n == 0
