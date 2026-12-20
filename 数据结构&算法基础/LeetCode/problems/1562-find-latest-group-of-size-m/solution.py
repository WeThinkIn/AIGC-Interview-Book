class Solution:
    def findLatestStep(self, arr, m):
        n = len(arr)
        if n == m:
            return n
        sizes = [0] * (n + 2)
        last = -1
        for i, x in enumerate(arr):
            a, b = sizes[x - 1], sizes[x + 1]
            if a == m or b == m:
                last = i
            sizes[x - a] = sizes[x + b] = a + b + 1
        return last
