class NumMatrix:
    def __init__(self, matrix):
        self.a = [r[:] for r in matrix]
        self.m, self.n = len(matrix), len(matrix[0])
        self.b = [[0] * (self.n + 1)] + [[0] + r for r in matrix]
        for row in self.b[1:]:
            for j in range(1, self.n + 1):
                p = j + (j & -j)
                if p <= self.n:
                    row[p] += row[j]
        for i in range(1, self.m + 1):
            p = i + (i & -i)
            if p <= self.m:
                for j in range(1, self.n + 1):
                    self.b[p][j] += self.b[i][j]

    def update(self, row, col, val):
        v = val - self.a[row][col]
        self.a[row][col] = val
        i = row + 1
        while i <= self.m:
            j = col + 1
            while j <= self.n:
                self.b[i][j] += v
                j += j & -j
            i += i & -i

    def _prefix(self, i, j):
        s = 0
        while i:
            y = j
            while y:
                s += self.b[i][y]
                y -= y & -y
            i -= i & -i
        return s

    def sumRegion(self, row1, col1, row2, col2):
        f = self._prefix
        return (
            f(row2 + 1, col2 + 1)
            - f(row1, col2 + 1)
            - f(row2 + 1, col1)
            + f(row1, col1)
        )
