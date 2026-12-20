class Solution:
    def countPairs(self, n, edges):
        parent = list(range(n))
        size = [1] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        pairs = n * (n - 1) // 2
        for a, b in edges:
            a, b = find(a), find(b)
            if a == b:
                continue
            if size[a] < size[b]:
                a, b = b, a
            pairs -= size[a] * size[b]
            parent[b] = a
            size[a] += size[b]
        return pairs
