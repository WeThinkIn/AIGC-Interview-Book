class Solution:
    def makeConnected(self, n, connections):
        if len(connections) < n - 1:
            return -1
        p = [-1] * n

        def find(i):
            while p[i] >= 0:
                if p[p[i]] >= 0:
                    p[i] = p[p[i]]
                i = p[i]
            return i

        parts = n
        for u, v in connections:
            a, b = find(u), find(v)
            if a == b:
                continue
            if p[a] > p[b]:
                a, b = b, a
            p[a] += p[b]
            p[b] = a
            parts -= 1
            if parts == 1:
                return 0
        return parts - 1
