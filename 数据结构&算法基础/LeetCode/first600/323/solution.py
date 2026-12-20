class Solution:
    def countComponents(self, n, edges):
        parent = list(range(n))
        sizes = [1] * n

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for x, y in edges:
            a, b = find(x), find(y)
            if a != b:
                if sizes[a] < sizes[b]:
                    a, b = b, a
                parent[b] = a
                sizes[a] += sizes[b]
                n -= 1
        return n
