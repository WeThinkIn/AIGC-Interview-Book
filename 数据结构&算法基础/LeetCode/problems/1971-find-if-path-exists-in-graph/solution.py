class Solution:
    def validPath(self, n, edges, source, destination):
        if source == destination:
            return True
        parent = list(range(n))
        size = [1] * n

        def root(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for x, y in edges:
            x, y = root(x), root(y)
            if x != y:
                if size[x] < size[y]:
                    x, y = y, x
                parent[y] = x
                size[x] += size[y]
        return root(source) == root(destination)
