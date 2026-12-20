class Solution:
    def solveNQueens(self, n):
        full = (1 << n) - 1
        values = ["." * i + "Q" + "." * (n - 1 - i) for i in range(n)]
        result = []
        path = []

        def dfs(cols, left, right, reflect):
            if cols == full:
                result.append([values[i] for i in path])
                if reflect:
                    result.append([values[n - 1 - i] for i in path])
                return
            free = full & ~(cols | left | right)
            while free:
                bit = free & -free
                free ^= bit
                path.append(bit.bit_length() - 1)
                dfs(cols | bit, (left | bit) << 1, (right | bit) >> 1, reflect)
                path.pop()

        for col in range((n + 1) // 2):
            bit = 1 << col
            path.append(col)
            dfs(bit, bit << 1, bit >> 1, col < n // 2)
            path.pop()
        return result
