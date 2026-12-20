from collections import Counter


class Solution:
    def gridIllumination(self, n, lamps, queries):
        on = set(map(tuple, lamps))
        rows = Counter()
        cols = Counter()
        diag = Counter()
        anti = Counter()
        for x, y in on:
            rows[x] += 1
            cols[y] += 1
            diag[x - y] += 1
            anti[x + y] += 1
        ans = []
        for x, y in queries:
            ans.append(int(bool(rows[x] or cols[y] or diag[x - y] or anti[x + y])))
            for i in (x - 1, x, x + 1):
                for j in (y - 1, y, y + 1):
                    if (i, j) in on:
                        on.remove((i, j))
                        rows[i] -= 1
                        cols[j] -= 1
                        diag[i - j] -= 1
                        anti[i + j] -= 1
        return ans
