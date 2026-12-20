from array import array


class CountIntervals:
    def __init__(self):
        self.left = array("I", [0, 0])
        self.right = array("I", [0, 0])
        self.size = array("I", [0, 0])

    def _node(self):
        idx = len(self.size)
        self.left.append(0)
        self.right.append(0)
        self.size.append(0)
        return idx

    def add(self, left, right):
        L, R, S = self.left, self.right, self.size

        def cover(p, a, b):
            if S[p] == b - a + 1:
                return
            if left <= a and b <= right:
                S[p] = b - a + 1
                return
            middle = (a + b) // 2
            if left <= middle:
                if not L[p]:
                    L[p] = self._node()
                cover(L[p], a, middle)
            if right > middle:
                if not R[p]:
                    R[p] = self._node()
                cover(R[p], middle + 1, b)
            S[p] = S[L[p]] + S[R[p]]

        cover(1, 1, 10**9)

    def count(self):
        return self.size[1]
