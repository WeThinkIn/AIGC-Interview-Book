class NumMatrix:
    def __init__(self, matrix):
        cols = len(matrix[0]) if matrix else 0
        self.sums = [[0] * (cols + 1)]
        for row in matrix:
            line = [0]
            running = 0
            prev = self.sums[-1]
            for j, x in enumerate(row, 1):
                running += x
                line.append(running + prev[j])
            self.sums.append(line)

    def sumRegion(self, row1, col1, row2, col2):
        a = self.sums[row1]
        b = self.sums[row2 + 1]
        return b[col2 + 1] - b[col1] - a[col2 + 1] + a[col1]
