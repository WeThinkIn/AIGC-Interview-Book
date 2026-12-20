class Solution:
    def sampleStats(self, count):
        n = sum(count)
        total = 0
        lo = next(i for i, k in enumerate(count) if k)
        hi = next(i for i in range(len(count) - 1, -1, -1) if count[i])
        mode = max(range(len(count)), key=count.__getitem__)
        a = (n - 1) // 2
        b = n // 2
        seen = 0
        for i, k in enumerate(count):
            total += i * k
            if seen <= a < seen + k:
                first = i
            if seen <= b < seen + k:
                second = i
            seen += k
        return [float(lo), float(hi), total / n, (first + second) / 2, float(mode)]
