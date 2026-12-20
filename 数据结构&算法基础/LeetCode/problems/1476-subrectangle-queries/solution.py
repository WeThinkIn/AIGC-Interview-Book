class SubrectangleQueries:
    def __init__(self, rectangle):
        self.base = rectangle
        self.changes = []

    def updateSubrectangle(self, row1, col1, row2, col2, newValue):
        self.changes.append((row1, col1, row2, col2, newValue))

    def getValue(self, row, col):
        for r, c, u, v, value in reversed(self.changes):
            if r <= row <= u and c <= col <= v:
                return value
        return self.base[row][col]
