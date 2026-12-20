from collections import deque


class Solution:
    def chaseGame(self, edges: list[list[int]], startA: int, startB: int) -> int:
        n = len(edges)
        graph = [[] for _ in range(n + 1)]
        for x, y in edges:
            graph[x].append(y)
            graph[y].append(x)
        if startB in graph[startA]:
            return 1

        def distances(start):
            steps = [-1] * (n + 1)
            steps[start] = 0
            queue = deque([start])
            while queue:
                v = queue.popleft()
                for u in graph[v]:
                    if steps[u] == -1:
                        steps[u] = steps[v] + 1
                        queue.append(u)
            return steps

        a, b = distances(startA), distances(startB)
        degree = list(map(len, graph))
        queue = deque(i for i in range(1, n + 1) if degree[i] == 1)
        while queue:
            v = queue.popleft()
            for u in graph[v]:
                if degree[u] > 1:
                    degree[u] -= 1
                    if degree[u] == 1:
                        queue.append(u)
        long_cycle = sum(x > 1 for x in degree) > 3
        best = 1
        for v in range(1, n + 1):
            if a[v] > b[v] + 1:
                if long_cycle and degree[v] > 1:
                    return -1
                best = max(best, a[v])
        return best
