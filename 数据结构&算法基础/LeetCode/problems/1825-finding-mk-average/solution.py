from collections import deque


class MKAverage:
    def __init__(self, m, k):
        self.m = m
        self.k = k
        self.q = deque()
        self.limit = 100000
        self.freq = [0] * (self.limit + 1)
        self.sums = [0] * (self.limit + 1)
        self.cache = None

    def _change(self, x, inc):
        i = x
        val = x * inc
        while i <= self.limit:
            self.freq[i] += inc
            self.sums[i] += val
            i += i & -i

    def addElement(self, num):
        self.q.append(num)
        self._change(num, 1)
        if len(self.q) > self.m:
            self._change(self.q.popleft(), -1)
        self.cache = None

    def _first(self, k):
        i = s = 0
        step = 1 << (self.limit.bit_length() - 1)
        while step:
            j = i + step
            if j <= self.limit and self.freq[j] < k:
                i = j
                k -= self.freq[j]
                s += self.sums[j]
            step >>= 1
        return s + (i + 1) * k

    def calculateMKAverage(self):
        if len(self.q) < self.m:
            return -1
        if self.cache is None:
            self.cache = (self._first(self.m - self.k) - self._first(self.k)) // (
                self.m - 2 * self.k
            )
        return self.cache
