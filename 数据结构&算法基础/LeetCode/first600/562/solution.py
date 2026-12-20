class Solution:
    def longestLine(self, mat):
        n = len(mat[0])
        vert = [0] * n
        diag = [0] * (n + 1)
        back = [0] * (n + 1)
        best = 0
        for row in mat:
            horizontal = last = 0
            for j, x in enumerate(row):
                old = diag[j]
                if x:
                    horizontal += 1
                    vert[j] += 1
                    diag[j] = last + 1
                    back[j] = back[j + 1] + 1
                    best = max(best, horizontal, vert[j], diag[j], back[j])
                else:
                    horizontal = vert[j] = diag[j] = back[j] = 0
                last = old
        return best
