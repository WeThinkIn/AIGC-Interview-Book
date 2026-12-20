from bisect import bisect_left, bisect_right
from collections import defaultdict


class MajorityChecker:
    @staticmethod
    def merge(a, b):
        x, k = a
        y, v = b
        if x == y:
            return x, k + v
        if k >= v:
            return x, k - v
        return y, v - k

    def __init__(self, arr):
        n = 1 << (len(arr) - 1).bit_length()
        self.n = n
        self.idx = defaultdict(list)
        self.tree = [(0, 0)] * (2 * n)
        for i, x in enumerate(arr):
            self.idx[x].append(i)
            self.tree[i + n] = (x, 1)
        for i in range(n - 1, 0, -1):
            self.tree[i] = self.merge(self.tree[i * 2], self.tree[i * 2 + 1])

    def query(self, left, right, threshold):
        a, b = left + self.n, right + self.n + 1
        result = (0, 0)
        while a < b:
            if a % 2:
                result = self.merge(result, self.tree[a])
                a += 1
            if b % 2:
                b -= 1
                result = self.merge(result, self.tree[b])
            a //= 2
            b //= 2
        x, k = result
        if not k:
            return -1
        entries = self.idx[x]
        return (
            x
            if bisect_right(entries, right) - bisect_left(entries, left) >= threshold
            else -1
        )
