class Solution:
    def longestPath(self, parent, s):
        n = len(parent)
        degree = [0] * n
        for i in range(1, n):
            degree[parent[i]] += 1
        q = [i for i, c in enumerate(degree) if c == 0]
        length = [1] * n
        best = 1
        for x in q:
            p = parent[x]
            if p < 0:
                continue
            if s[p] != s[x]:
                best = max(best, length[p] + length[x])
                length[p] = max(length[p], length[x] + 1)
            degree[p] -= 1
            if degree[p] == 0:
                q.append(p)
        return best
