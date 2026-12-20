class BookMyShow:
    def __init__(self, n, m):
        self.m = m
        self.base = 1 << (n - 1).bit_length()
        b = self.base
        self.total = [0] * (2 * b)
        self.peak = [0] * (2 * b)
        self.total[b : b + n] = [m] * n
        self.peak[b : b + n] = [m] * n
        for i in range(b - 1, 0, -1):
            self._pull(i)

    def _pull(self, i):
        self.total[i] = self.total[2 * i] + self.total[2 * i + 1]
        self.peak[i] = max(self.peak[2 * i], self.peak[2 * i + 1])

    def gather(self, k, maxRow):
        if self.peak[1] < k:
            return []
        p = 1
        while p < self.base:
            p *= 2
            if self.peak[p] < k:
                p += 1
        r = p - self.base
        if r > maxRow:
            return []
        start = self.m - self.total[p]
        self.total[p] -= k
        self.peak[p] = self.total[p]
        while p > 1:
            p //= 2
            self._pull(p)
        return [r, start]

    def scatter(self, k, maxRow):
        total, peak = self.total, self.peak
        if total[1] < k:
            return False
        p = 1
        remaining = k
        while p < self.base:
            p *= 2
            if total[p] < remaining:
                remaining -= total[p]
                p += 1
        if p - self.base > maxRow:
            return False
        total[p] -= remaining
        peak[p] = total[p]
        while p > 1:
            if p % 2:
                total[p - 1] = peak[p - 1] = 0
            p //= 2
            self._pull(p)
        return True
