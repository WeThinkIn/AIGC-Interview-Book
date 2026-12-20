from heapq import heappush, heappop


class ExamRoom:
    def __init__(self, n):
        self.n = n
        self.gaps = []
        self.left = {}
        self.right = {}
        self._join(-1, n)

    def _join(self, a, b):
        self.right[a] = b
        self.left[b] = a
        if b - a < 2:
            return
        seat = 0 if a == -1 else self.n - 1 if b == self.n else (a + b) // 2
        distance = b if a == -1 else seat - a
        heappush(self.gaps, (-distance, seat, a, b))

    def seat(self):
        while self.gaps:
            _, pos, a, b = heappop(self.gaps)
            if self.right.get(a) == b:
                self._join(a, pos)
                self._join(pos, b)
                return pos

    def leave(self, p):
        self._join(self.left.pop(p), self.right.pop(p))
