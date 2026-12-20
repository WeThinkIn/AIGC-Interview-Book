class Solution:
    def maxNumEdgesToRemove(self, n, edges):
        def find(p, x):
            while p[x] >= 0:
                if p[p[x]] >= 0:
                    p[x] = p[p[x]]
                x = p[x]
            return x

        def join(p, x, y):
            a, b = find(p, x), find(p, y)
            if a == b:
                return 0
            if p[a] > p[b]:
                a, b = b, a
            p[a] += p[b]
            p[b] = a
            return 1

        a = [-1] * (n + 1)
        shared = sum(join(a, x, y) for t, x, y in edges if t == 3)
        b = a.copy()
        ac = sum(join(a, x, y) for t, x, y in edges if t == 1)
        bc = sum(join(b, x, y) for t, x, y in edges if t == 2)
        if shared + ac != n - 1 or shared + bc != n - 1:
            return -1
        return len(edges) - shared - ac - bc
