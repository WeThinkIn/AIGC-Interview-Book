class Solution:
    def longestIncreasingPath(self, matrix):
        m, n = len(matrix), len(matrix[0])
        degree = [[0] * n for _ in range(m)]
        layer = []

        def near(i, j):
            if i:
                yield i - 1, j
            if i + 1 < m:
                yield i + 1, j
            if j:
                yield i, j - 1
            if j + 1 < n:
                yield i, j + 1

        for i in range(m):
            for j in range(n):
                d = sum(matrix[u][v] > matrix[i][j] for u, v in near(i, j))
                degree[i][j] = d
                if d == 0:
                    layer.append((i, j))
        length = 0
        while layer:
            length += 1
            following = []
            for i, j in layer:
                for u, v in near(i, j):
                    if matrix[u][v] < matrix[i][j]:
                        degree[u][v] -= 1
                        if not degree[u][v]:
                            following.append((u, v))
            layer = following
        return length
