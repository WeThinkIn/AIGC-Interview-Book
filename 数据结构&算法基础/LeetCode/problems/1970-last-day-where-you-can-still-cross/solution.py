class Solution:
    def latestDayToCross(self, row, col, cells):
        n = row * col
        parent = list(range(n + 2))
        size = [1] * (n + 2)
        land = bytearray(n)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            a, b = find(i), find(j)
            if a != b:
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]

        for d in range(n - 1, -1, -1):
            x, y = cells[d]
            u = (x - 1) * col + y - 1
            land[u] = 1
            if x == 1:
                union(u, n)
            if x == row:
                union(u, n + 1)
            if y > 1 and land[u - 1]:
                union(u, u - 1)
            if y < col and land[u + 1]:
                union(u, u + 1)
            if x > 1 and land[u - col]:
                union(u, u - col)
            if x < row and land[u + col]:
                union(u, u + col)
            if find(n) == find(n + 1):
                return d
