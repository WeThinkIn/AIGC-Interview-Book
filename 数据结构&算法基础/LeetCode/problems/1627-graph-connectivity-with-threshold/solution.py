class Solution:
    def areConnected(self, n, threshold, queries):
        if threshold == 0:
            return [True] * len(queries)
        parent = [-1] * (n + 1)

        def find(x):
            while parent[x] >= 0:
                if parent[parent[x]] >= 0:
                    parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for d in range(threshold + 1, n // 2 + 1):
            for x in range(2 * d, n + 1, d):
                a, b = find(d), find(x)
                if a != b:
                    if parent[a] > parent[b]:
                        a, b = b, a
                    parent[a] += parent[b]
                    parent[b] = a
        return [find(x) == find(y) for x, y in queries]
