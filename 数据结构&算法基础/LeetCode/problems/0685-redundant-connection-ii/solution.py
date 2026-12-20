class Solution:
    def findRedundantDirectedConnection(self, edges):
        size = len(edges)
        incoming = [-1] * (size + 1)
        first = second = -1
        for i, (u, v) in enumerate(edges):
            if incoming[v] >= 0:
                first, second = incoming[v], i
            else:
                incoming[v] = i
        parent = list(range(size + 1))
        rank = [0] * (size + 1)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, (u, v) in enumerate(edges):
            if i == second:
                continue
            a, b = find(u), find(v)
            if a == b:
                return edges[first if first >= 0 else i]
            if rank[a] < rank[b]:
                a, b = b, a
            parent[b] = a
            if rank[a] == rank[b]:
                rank[a] += 1
        return edges[second]
