class Solution:
    def maxRunTime(self, n, batteries):
        batteries.sort()
        total = sum(batteries)
        i = len(batteries) - 1
        while batteries[i] > total // n:
            total -= batteries[i]
            n -= 1
            i -= 1
        return total // n
