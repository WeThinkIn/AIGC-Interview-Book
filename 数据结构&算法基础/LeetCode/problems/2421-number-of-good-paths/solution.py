class Solution:
    def numberOfGoodPaths(self, vals, edges):
        n = len(vals)
        parent = list(range(n))
        size = [1] * n
        peak = vals[:]
        count = [1] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ans = n
        for i, j in sorted(edges, key=lambda e: max(vals[e[0]], vals[e[1]])):
            x, y = find(i), find(j)
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            size[x] += size[y]
            if peak[x] == peak[y]:
                ans += count[x] * count[y]
                count[x] += count[y]
            elif peak[x] < peak[y]:
                peak[x] = peak[y]
                count[x] = count[y]
        return ans
