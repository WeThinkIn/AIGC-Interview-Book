class Solution:
    def maxPartitionFactor(self, points):
        n = len(points)
        if n == 2:
            return 0
        edges = []
        for i, (x, y) in enumerate(points):
            for j in range(i):
                a, b = points[j]
                edges.append((abs(x - a) + abs(y - b), i, j))
        edges.sort()
        parent = list(range(2 * n))
        size = [1] * (2 * n)

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            x, y = root(x), root(y)
            if x == y:
                return
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            size[x] += size[y]

        for d, u, v in edges:
            if root(u) == root(v):
                return d
            union(u, n + v)
            union(v, n + u)
