class Solution:
    def minimumFuelCost(self, roads, seats):
        n = len(roads) + 1
        adj = [[] for _ in range(n)]
        degree = [0] * n
        for u, v in roads:
            adj[u].append(v)
            adj[v].append(u)
            degree[u] += 1
            degree[v] += 1
        count = [1] * n
        queue = [i for i in range(1, n) if degree[i] == 1]
        fuel = 0
        for u in queue:
            degree[u] = 0
            fuel += (count[u] + seats - 1) // seats
            for v in adj[u]:
                if degree[v]:
                    count[v] += count[u]
                    degree[v] -= 1
                    if v and degree[v] == 1:
                        queue.append(v)
                    break
        return fuel
