from collections import deque


class Solution:
    def minimalSteps(self, maze: list[str]) -> int:
        h, w = len(maze), len(maze[0])
        k = w + 2
        grid = "#" * k + "".join("#" + row + "#" for row in maze) + "#" * k
        start, finish = grid.index("S"), grid.index("T")
        switches = [i for i, ch in enumerate(grid) if ch == "M"]
        stones = [i for i, ch in enumerate(grid) if ch == "O"]
        inf = 10**9

        def bfs(origin):
            dist = [inf] * len(grid)
            dist[origin] = 0
            queue = deque([origin])
            while queue:
                u = queue.popleft()
                for v in (u - 1, u + 1, u - k, u + k):
                    if dist[v] == inf and grid[v] != "#":
                        dist[v] = dist[u] + 1
                        queue.append(v)
            return dist

        from_start = bfs(start)
        if from_start[finish] == inf:
            return -1
        if not switches:
            return from_start[finish]
        if not any(from_start[u] < inf for u in stones) or any(
            from_start[u] == inf for u in switches
        ):
            return -1
        n = len(switches)
        distances, last = [], []
        for pos in switches + [start]:
            dist = from_start if pos == start else bfs(pos)
            distances.append([dist[u] for u in stones])
            last.append(dist[finish])
        cost = [
            [min(a + b for a, b in zip(x, y)) for y in distances[:n]] for x in distances
        ]
        limit = 1 << n
        dp = [[inf] * n for _ in range(limit)]
        for i in range(n):
            dp[1 << i][i] = cost[n][i]
        for mask in range(1, limit - 1):
            left = mask
            row = dp[mask]
            while left:
                bit = left & -left
                left ^= bit
                i = bit.bit_length() - 1
                base, travel = row[i], cost[i]
                pending = limit - 1 - mask
                while pending:
                    take = pending & -pending
                    pending ^= take
                    j = take.bit_length() - 1
                    nxt = dp[mask | take]
                    value = base + travel[j]
                    if value < nxt[j]:
                        nxt[j] = value
        return min(dp[-1][i] + last[i] for i in range(n))
