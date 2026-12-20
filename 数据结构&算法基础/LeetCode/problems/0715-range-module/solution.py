from bisect import bisect_left, bisect_right


class RangeModule:
    def __init__(self):
        self.ends = []

    def addRange(self, left, right):
        a = self.ends
        i, j = bisect_left(a, left), bisect_right(a, right)
        a[i:j] = ([] if i & 1 else [left]) + ([] if j & 1 else [right])

    def queryRange(self, left, right):
        a = self.ends
        i = bisect_right(a, left)
        return bool(i & 1) and i == bisect_left(a, right)

    def removeRange(self, left, right):
        a = self.ends
        i, j = bisect_left(a, left), bisect_right(a, right)
        a[i:j] = ([left] if i & 1 else []) + ([right] if j & 1 else [])
