from collections import deque


class Solution:
    def updateMatrix(self, mat: list[list[int]]) -> list[list[int]]:
        rows, cols = len(mat), len(mat[0])
        dist = [[-1] * cols for _ in mat]
        queue = deque()
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                if x == 0:
                    dist[i][j] = 0
                    queue.append((i, j))
        while queue:
            r, c = queue.popleft()
            for i, j in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= i < rows and 0 <= j < cols and dist[i][j] == -1:
                    dist[i][j] = dist[r][c] + 1
                    queue.append((i, j))
        return dist
