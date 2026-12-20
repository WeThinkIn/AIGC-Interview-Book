class SummaryRanges:
    def __init__(self):
        self.parent = {}
        self.ends = {}

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def addNum(self, value):
        if value in self.parent:
            return
        self.parent[value] = value
        self.ends[value] = [value, value]
        for x in (value - 1, value + 1):
            if x not in self.parent:
                continue
            a, b = self.find(value), self.find(x)
            if a == b:
                continue
            if self.ends[a][1] - self.ends[a][0] < self.ends[b][1] - self.ends[b][0]:
                a, b = b, a
            self.parent[b] = a
            lo, hi = self.ends.pop(b)
            self.ends[a] = [min(lo, self.ends[a][0]), max(hi, self.ends[a][1])]

    def getIntervals(self):
        return [row.copy() for row in sorted(self.ends.values())]
