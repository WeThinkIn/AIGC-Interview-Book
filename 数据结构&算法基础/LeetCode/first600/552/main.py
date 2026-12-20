class Solution:
    def checkRecord(self, n):
        mod = 10**9 + 7

        def multiply(a, b):
            cols = list(zip(*b))
            return [
                [sum(x * y for x, y in zip(row, col)) % mod for col in cols]
                for row in a
            ]

        step = [
            [1, 1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
        ]
        v = [[1], [0], [0], [0], [0], [0]]
        while n:
            if n & 1:
                v = multiply(step, v)
            n >>= 1
            if n:
                step = multiply(step, step)
        return sum(row[0] for row in v) % mod
