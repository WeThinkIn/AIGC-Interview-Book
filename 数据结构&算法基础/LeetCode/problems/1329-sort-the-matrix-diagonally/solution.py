from collections import defaultdict


class Solution:
    def diagonalSort(self, mat):
        groups = defaultdict(list)
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                groups[i - j].append(x)
        for g in groups.values():
            g.sort(reverse=True)
        return [
            [groups[i - j].pop() for j in range(len(row))] for i, row in enumerate(mat)
        ]
