from collections import deque


class Solution:
    def nearestExit(self, maze, entrance):
        m, n = len(maze), len(maze[0])
        x, y = entrance
        q = deque([(x, y, 0)])
        maze[x][y] = "+"
        while q:
            i, j, d = q.popleft()
            for a, b in ((i + 1, j), (i - 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < m and 0 <= b < n and maze[a][b] == ".":
                    if a == 0 or a == m - 1 or b == 0 or b == n - 1:
                        return d + 1
                    maze[a][b] = "+"
                    q.append((a, b, d + 1))
        return -1
