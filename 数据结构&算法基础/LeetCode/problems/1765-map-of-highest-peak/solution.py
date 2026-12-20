class Solution:
    def highestPeak(self, isWater):
        a = isWater
        m, n = len(a), len(a[0])
        inf = m + n
        for i, row in enumerate(a):
            for j, x in enumerate(row):
                row[j] = (
                    0
                    if x
                    else 1 + min(a[i - 1][j] if i else inf, row[j - 1] if j else inf)
                )
        for i in range(m - 1, -1, -1):
            row = a[i]
            for j in range(n - 1, -1, -1):
                if row[j]:
                    row[j] = min(
                        row[j],
                        1 + (a[i + 1][j] if i + 1 < m else inf),
                        1 + (row[j + 1] if j + 1 < n else inf),
                    )
        return a
