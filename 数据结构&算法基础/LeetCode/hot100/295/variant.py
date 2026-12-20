class MedianFinder:
    def __init__(self):
        self.freq = [0] * 200002
        self.size = 0

    def addNum(self, num):
        self.size += 1
        i = num + 100001
        while i < len(self.freq):
            self.freq[i] += 1
            i += i & -i

    def _kth(self, k):
        pos = 0
        step = 1 << (len(self.freq).bit_length() - 1)
        while step:
            q = pos + step
            if q < len(self.freq) and self.freq[q] < k:
                k -= self.freq[q]
                pos = q
            step >>= 1
        return pos - 100000

    def findMedian(self):
        mid = (self.size + 1) // 2
        x = self._kth(mid)
        return float(x) if self.size % 2 else (x + self._kth(mid + 1)) / 2
