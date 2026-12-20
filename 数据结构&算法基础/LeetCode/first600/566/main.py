from itertools import chain, islice


class Solution:
    def matrixReshape(self, mat, r, c):
        if len(mat) * len(mat[0]) != r * c:
            return mat
        it = chain.from_iterable(mat)
        return [list(islice(it, c)) for _ in range(r)]
