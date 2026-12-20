class Solution:
    def smallestRepunitDivByK(self, k):
        if k % 2 == 0 or k % 5 == 0:
            return -1
        r = 0
        for i in range(1, k + 1):
            r = (10 * r + 1) % k
            if not r:
                return i
        return -1
