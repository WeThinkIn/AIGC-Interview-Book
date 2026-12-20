class Solution:
    def numIslands2(self, m, n, positions):
        parent = {}
        size = {}

        def find(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ans = []
        count = 0
        for i, j in positions:
            p = i * n + j
            if p not in parent:
                parent[p] = p
                size[p] = 1
                count += 1
                for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    z = x * n + y
                    if 0 <= x < m and 0 <= y < n and z in parent:
                        a, b = find(p), find(z)
                        if a == b:
                            continue
                        if size[a] < size[b]:
                            a, b = b, a
                        parent[b] = a
                        size[a] += size[b]
                        count -= 1
            ans.append(count)
        return ans
