from collections import defaultdict, Counter


class DetectSquares:
    def __init__(self):
        self.cols = defaultdict(Counter)

    def add(self, point):
        x, y = point
        self.cols[x][y] += 1

    def count(self, point):
        x, y = point
        ans = 0
        for b, c in self.cols.get(x, {}).items():
            if b == y:
                continue
            d = b - y
            for a in (x - d, x + d):
                col = self.cols.get(a)
                if col:
                    ans += c * col[y] * col[b]
        return ans
