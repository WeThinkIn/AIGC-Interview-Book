class Solution:
    def setZeroes(self, matrix: list[list[int]]) -> None:
        rows = set()
        columns = set()
        for i, line in enumerate(matrix):
            if 0 in line:
                rows.add(i)
                columns.update(j for j, v in enumerate(line) if v == 0)
        if not rows:
            return
        zeros = [0] * len(matrix[0])
        for i, line in enumerate(matrix):
            if i in rows:
                line[:] = zeros
            else:
                for j in columns:
                    line[j] = 0
