class Solution:
    def spiralMatrixIII(self, rows, cols, rStart, cStart):
        i, j = rStart, cStart
        out = [[i, j]]
        length = 1
        directions = ((0, 1), (1, 0), (0, -1), (-1, 0))
        d = 0
        while len(out) < rows * cols:
            for _ in range(2):
                u, v = directions[d % 4]
                for _ in range(length):
                    i += u
                    j += v
                    if 0 <= i < rows and 0 <= j < cols:
                        out.append([i, j])
                d += 1
            length += 1
        return out
