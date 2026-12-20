from collections import Counter


class Solution:
    def minimumHammingDistance(self, source, target, allowedSwaps):
        n = len(source)
        parent = list(range(n))

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        size = [1] * n
        for i, j in allowedSwaps:
            u, v = find(i), find(j)
            if u != v:
                if size[u] < size[v]:
                    u, v = v, u
                parent[v] = u
                size[u] += size[v]
        pool = Counter((find(i), x) for i, x in enumerate(source))
        ans = 0
        for i, x in enumerate(target):
            key = (find(i), x)
            if pool[key]:
                pool[key] -= 1
            else:
                ans += 1
        return ans
