from heapq import heappush, heappop


class Solution:
    def shortestDistance(self, maze, start, destination):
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
        dist = {tuple(start): 0}
        pq = [(0, *start)]
        while pq:
            d, r, c = heappop(pq)
            if d != dist[r, c]:
                continue
            if (r, c) == goal:
                return d
            for x, y, w, _ in moves(r, c):
                if (x, y) not in dist or d + w < dist[x, y]:
                    dist[x, y] = d + w
                    heappush(pq, (d + w, x, y))
        return -1
