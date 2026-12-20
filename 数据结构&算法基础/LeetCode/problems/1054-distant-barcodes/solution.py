from collections import Counter


class Solution:
    def rearrangeBarcodes(self, barcodes):
        counts = Counter(barcodes)
        most = max(counts, key=counts.get)
        out = [0] * len(barcodes)
        i = 0

        def fill(v, count, i):
            for _ in range(count):
                if i >= len(out):
                    i = 1
                out[i] = v
                i += 2
            return i

        i = fill(most, counts.pop(most), i)
        for v, num in counts.items():
            i = fill(v, num, i)
        return out
