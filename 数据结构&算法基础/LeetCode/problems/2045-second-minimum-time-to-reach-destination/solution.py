from collections import deque


class Solution:
    def secondMinimum(self, n, edges, time, change):
        adj = [[] for _ in range(n + 1)]
        for x, y in edges:
            adj[x].append(y)
            adj[y].append(x)
        first = [-1] * (n + 1)
        second = [-1] * (n + 1)
        first[1] = 0
        q = deque([(1, 0)])
        while q:
            x, d = q.popleft()
            if x == n and d == second[n]:
                break
            for y in adj[x]:
                if first[y] < 0:
                    first[y] = d + 1
                elif first[y] != d + 1 and second[y] < 0:
                    second[y] = d + 1
                else:
                    continue
                q.append((y, d + 1))
        now = 0
        for _ in range(second[n]):
            if (now // change) & 1:
                now += change - now % change
            now += time
        return now
