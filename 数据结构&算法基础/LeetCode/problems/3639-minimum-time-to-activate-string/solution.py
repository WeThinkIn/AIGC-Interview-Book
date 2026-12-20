class Solution:
    def minTime(self, s, order, k):
        n = len(s)
        total = n * (n + 1) // 2
        if k > total:
            return -1
        length = [0] * (n + 2)
        for t in range(n - 1, -1, -1):
            i = order[t] + 1
            a = length[i - 1]
            b = length[i + 1]
            total -= (a + 1) * (b + 1)
            if total < k:
                return t
            length[i - a] = length[i + b] = a + b + 1
