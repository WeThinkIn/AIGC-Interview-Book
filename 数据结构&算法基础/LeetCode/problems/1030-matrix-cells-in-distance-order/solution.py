class Solution:
    def allCellsDistOrder(self, rows, cols, rCenter, cCenter):
        groups = [[] for _ in range(rows + cols - 1)]
        for i in range(rows):
            for j in range(cols):
                groups[abs(i - rCenter) + abs(j - cCenter)].append([i, j])
        return [p for g in groups for p in g]
