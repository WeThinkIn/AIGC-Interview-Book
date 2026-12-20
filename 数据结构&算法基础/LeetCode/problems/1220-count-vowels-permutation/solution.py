class Solution:
    def countVowelPermutation(self, n):
        mod = 1_000_000_007
        matrix = [
            [0, 1, 1, 0, 1],
            [1, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0],
        ]

        def mul(x, y):
            cols = list(zip(*y))
            return [
                [sum(a * b for a, b in zip(row, col)) % mod for col in cols]
                for row in x
            ]

        v = [[1]] * 5
        n -= 1
        while n:
            if n & 1:
                v = mul(matrix, v)
            n >>= 1
            if n:
                matrix = mul(matrix, matrix)
        return sum(row[0] for row in v) % mod
