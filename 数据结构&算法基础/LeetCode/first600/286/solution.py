from collections import deque


class Solution:
    def wallsAndGates(self, rooms):
        if not rooms:
            return
        m, n = len(rooms), len(rooms[0])
        q = deque(
            (i, j) for i, row in enumerate(rooms) for j, x in enumerate(row) if x == 0
        )
        while q:
            i, j = q.popleft()
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < m and 0 <= b < n and rooms[a][b] == 2147483647:
                    rooms[a][b] = rooms[i][j] + 1
                    q.append((a, b))
