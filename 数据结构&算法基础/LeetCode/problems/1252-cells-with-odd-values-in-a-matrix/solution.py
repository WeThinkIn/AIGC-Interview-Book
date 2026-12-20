class Solution:
    def oddCells(self, m, n, indices):
        rows = bytearray(m)
        cols = bytearray(n)
        for i, j in indices:
            rows[i] ^= 1
            cols[j] ^= 1
        a, b = sum(rows), sum(cols)
        return a * (n - b) + (m - a) * b
