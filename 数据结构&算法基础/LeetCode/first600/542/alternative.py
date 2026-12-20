class Solution:
    def updateMatrix(self, mat):
        m, n = len(mat), len(mat[0])
        inf = m + n
        dist = [[0] * n for _ in range(m)]
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                if x:
                    a = dist[i - 1][j] if i else inf
                    b = dist[i][j - 1] if j else inf
                    dist[i][j] = min(a, b) + 1
        for i in range(m - 1, -1, -1):
            row = dist[i]
            for j in range(n - 1, -1, -1):
                if row[j] > 1:
                    if i + 1 < m and dist[i + 1][j] + 1 < row[j]:
                        row[j] = dist[i + 1][j] + 1
                    if j + 1 < n and row[j + 1] + 1 < row[j]:
                        row[j] = row[j + 1] + 1
        return dist
