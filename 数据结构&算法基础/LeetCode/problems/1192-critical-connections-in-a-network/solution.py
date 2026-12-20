class Solution:
    def criticalConnections(self, n, connections):
        graph = [[] for _ in range(n)]
        for a, b in connections:
            graph[a].append(b)
            graph[b].append(a)
        time = [-1] * n
        low = [0] * n
        parent = [-1] * n
        pos = [0] * n
        stack = [0]
        time[0] = 0
        clock = 0
        ans = []
        while stack:
            u = stack[-1]
            if pos[u] == len(graph[u]):
                stack.pop()
                p = parent[u]
                if p >= 0:
                    if low[u] > time[p]:
                        ans.append([p, u])
                    if low[u] < low[p]:
                        low[p] = low[u]
                continue
            v = graph[u][pos[u]]
            pos[u] += 1
            if v == parent[u]:
                continue
            if time[v] < 0:
                clock += 1
                time[v] = low[v] = clock
                parent[v] = u
                stack.append(v)
            elif time[v] < low[u]:
                low[u] = time[v]
        return ans
