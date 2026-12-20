from collections import defaultdict


class Solution:
    def matrixRankTransform(self, matrix):
        m, n = len(matrix), len(matrix[0])
        groups = defaultdict(list)
        for i, row in enumerate(matrix):
            for j, x in enumerate(row):
                groups[x].append((i, m + j))
        rank = [0] * (n + m)
        out = [[0] * n for _ in range(m)]
        for x in sorted(groups):
            entries = groups[x]
            if len(entries) == 1:
                i, j = entries[0]
                rank[i] = rank[j] = out[i][j - m] = 1 + max(rank[i], rank[j])
                continue
            parent = {}

            def root(i):
                parent.setdefault(i, i)
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            for i, j in entries:
                parent[root(i)] = root(j)
            levels = {}
            for i, j in entries:
                k = root(i)
                levels[k] = max(levels.get(k, 0), rank[i] + 1, rank[j] + 1)
            for i, j in entries:
                rank[i] = rank[j] = out[i][j - m] = levels[root(i)]
        return out
