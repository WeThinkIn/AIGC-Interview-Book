class Solution:
    def isSelfCrossing(self, distance):
        d = distance
        n = len(d)
        i = 2
        while i < n and d[i] > d[i - 2]:
            i += 1
        if i >= n:
            return False
        if (i == 3 and d[i] == d[i - 2]) or (i >= 4 and d[i] + d[i - 4] >= d[i - 2]):
            if i + 1 < n and d[i + 1] >= d[i - 1] - d[i - 3]:
                return True
            i += 1
        i += 1
        while i < n and d[i] < d[i - 2]:
            i += 1
        return i < n
