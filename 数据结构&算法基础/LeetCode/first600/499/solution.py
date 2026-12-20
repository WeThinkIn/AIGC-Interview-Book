from heapq import heappush, heappop


class Solution:
    def findShortestWay(self, maze, ball, hole):
        goal = tuple(hole)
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
                    if (x, y) == goal:
                        break
                if (x, y) != (r, c):
                    yield x, y, abs(x - r) + abs(y - c), letter

        dist = {tuple(ball): (0, "")}
        pq = [(0, "", *ball)]
        while pq:
            steps, path, r, c = heappop(pq)
            if (steps, path) != dist[r, c]:
                continue
            if (r, c) == goal:
                return path
            for x, y, delta, letter in moves(r, c):
                new = (steps + delta, path + letter)
                if (x, y) not in dist or new < dist[x, y]:
                    dist[x, y] = new
                    heappush(pq, (*new, x, y))
        return "impossible"
