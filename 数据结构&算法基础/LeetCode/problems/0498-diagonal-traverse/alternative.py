from collections import defaultdict


class Solution:
    def findDiagonalOrder(self, mat):
        lines = defaultdict(list)
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                lines[i + j].append(x)
        ans = []
        for i, v in lines.items():
            ans.extend(v if i % 2 else reversed(v))
        return ans
