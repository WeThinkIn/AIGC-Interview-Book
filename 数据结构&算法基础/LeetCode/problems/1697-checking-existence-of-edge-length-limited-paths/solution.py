class Solution:
    def distanceLimitedPathsExist(self, n, edgeList, queries):
        parent = [-1] * n

        def find(x):
            while parent[x] >= 0:
                if parent[parent[x]] >= 0:
                    parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        edgeList.sort(key=lambda e: e[2])
        ans = [False] * len(queries)
        j = 0
        for i in sorted(range(len(queries)), key=lambda i: queries[i][2]):
            a, b, limit = queries[i]
            while j < len(edgeList) and edgeList[j][2] < limit:
                x, y, _ = edgeList[j]
                x, y = find(x), find(y)
                if x != y:
                    if parent[x] > parent[y]:
                        x, y = y, x
                    parent[x] += parent[y]
                    parent[y] = x
                j += 1
            ans[i] = find(a) == find(b)
        return ans
