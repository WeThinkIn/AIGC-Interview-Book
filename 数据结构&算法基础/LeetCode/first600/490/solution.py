from collections import deque


class Solution:
    def hasPath(self, maze, start, destination):
        m, n = len(maze), len(maze[0])

        def moves(r, c):
            for dr, dc, letter in (
                (1, 0, "d"),
                (0, -1, "l"),
                (0, 1, "r"),
                (-1, 0, "u"),
            ):
                x, y = r, c
                while 0 <= x + dr < m and 0 <= y + dc < n and maze[x + dr][y + dc] == 0:
                    x += dr
                    y += dc

                if (x, y) != (r, c):
                    yield x, y, abs(x - r) + abs(y - c), letter

        goal = tuple(destination)
        queue = deque([tuple(start)])
        seen = set(queue)
        while queue:
            p = queue.popleft()
            if p == goal:
                return True
            for x, y, _, _ in moves(*p):
                if (x, y) not in seen:
                    seen.add((x, y))
                    queue.append((x, y))
        return False
