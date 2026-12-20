from itertools import chain


class Solution:
    def matrixReshape(self, mat, r, c):
        if len(mat) * len(mat[0]) != r * c:
            return mat
        flat = list(chain.from_iterable(mat))
        return [flat[i : i + c] for i in range(0, len(flat), c)]
