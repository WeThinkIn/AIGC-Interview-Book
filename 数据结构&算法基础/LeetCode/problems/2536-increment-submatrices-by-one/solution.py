class Solution:
    def rangeAddQueries(self, n, queries):
        d = [[0] * n for _ in range(n)]
        for a, b, c, e in queries:
            d[a][b] += 1
            if e + 1 < n:
                d[a][e + 1] -= 1
            if c + 1 < n:
                d[c + 1][b] -= 1
                if e + 1 < n:
                    d[c + 1][e + 1] += 1
        for i, row in enumerate(d):
            v = 0
            for j, x in enumerate(row):
                v += x
                row[j] = v + (d[i - 1][j] if i else 0)
        return d
