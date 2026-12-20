class Solution:
    def multiply(self, mat1, mat2):
        m, n = len(mat1), len(mat2[0])
        right = [[(j, x) for j, x in enumerate(row) if x] for row in mat2]
        out = [[0] * n for _ in range(m)]
        for i, row in enumerate(mat1):
            for t, x in enumerate(row):
                if x:
                    for j, y in right[t]:
                        out[i][j] += x * y
        return out
