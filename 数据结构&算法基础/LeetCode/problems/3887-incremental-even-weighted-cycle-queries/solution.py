class Solution:
    def numberOfEdgesAdded(self, n, edges):
        parent = list(range(n))
        size = [1] * n
        parity = [0] * n

        def find(x):
            if parent[x] != x:
                p = parent[x]
                parent[x] = find(p)
                parity[x] ^= parity[p]
            return parent[x]

        kept = 0
        for a, b, w in edges:
            x, y = find(a), find(b)
            required = parity[a] ^ parity[b] ^ w
            if x == y:
                kept += required == 0
                continue
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            parity[y] = required
            size[x] += size[y]
            kept += 1
        return kept
