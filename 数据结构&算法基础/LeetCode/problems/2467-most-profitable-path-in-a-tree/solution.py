class Solution:
    def mostProfitablePath(self, edges, bob, amount):
        n = len(amount)
        adj = [[] for _ in amount]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        parent = [-1] * n
        depth = [0] * n
        q = [0]
        for x in q:
            for y in adj[x]:
                if y != parent[x]:
                    parent[y] = x
                    depth[y] = depth[x] + 1
                    q.append(y)
        time = 0
        values = amount[:]
        while bob != -1:
            if depth[bob] > time:
                values[bob] = 0
            elif depth[bob] == time:
                values[bob] //= 2
            bob = parent[bob]
            time += 1
        for x in reversed(q):
            if x and len(adj[x]) == 1:
                continue
            values[x] += max(values[y] for y in adj[x] if y != parent[x])
        return values[0]
