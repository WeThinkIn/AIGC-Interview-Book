class Solution:
    def minFlips(self, mat):
        m, n = len(mat), len(mat[0])
        state = sum(
            x << (i * n + j) for i, row in enumerate(mat) for j, x in enumerate(row)
        )
        masks = []
        for i in range(m):
            for j in range(n):
                masks.append(
                    sum(
                        1 << (a * n + b)
                        for a, b in (
                            (i, j),
                            (i - 1, j),
                            (i + 1, j),
                            (i, j - 1),
                            (i, j + 1),
                        )
                        if 0 <= a < m and 0 <= b < n
                    )
                )
        seen = {state}
        q = [(state, 0)]
        for x, d in q:
            if not x:
                return d
            for v in masks:
                y = x ^ v
                if y not in seen:
                    seen.add(y)
                    q.append((y, d + 1))
        return -1
