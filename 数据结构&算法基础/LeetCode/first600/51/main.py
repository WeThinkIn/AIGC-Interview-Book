class Solution:
    def solveNQueens(self, n):
        mask = (1 << n) - 1
        rows = ["." * i + "Q" + "." * (n - 1 - i) for i in range(n)]
        path, result = [], []

        def visit(columns, left_diag, right_diag):
            if columns == mask:
                result.append(path.copy())
                return
            available = mask & ~(columns | left_diag | right_diag)
            while available:
                bit = available & -available
                available ^= bit
                path.append(rows[bit.bit_length() - 1])
                visit(columns | bit, (left_diag | bit) << 1, (right_diag | bit) >> 1)
                path.pop()

        visit(0, 0, 0)
        return result
