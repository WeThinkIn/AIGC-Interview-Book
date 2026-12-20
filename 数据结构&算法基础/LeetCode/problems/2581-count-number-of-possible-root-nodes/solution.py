class Solution:
    def rootCount(self, edges, guesses, k):
        n = len(edges) + 1
        g = [[] for _ in range(n)]
        for a, b in edges:
            g[a].append(b)
            g[b].append(a)
        s = set(map(tuple, guesses))
        parent = [-1] * n
        order = [0]
        score = [0] * n
        for x in order:
            for y in g[x]:
                if y != parent[x]:
                    parent[y] = x
                    order.append(y)
                    score[0] += (x, y) in s
        for y in order[1:]:
            x = parent[y]
            score[y] = score[x] - ((x, y) in s) + ((y, x) in s)
        return sum(v >= k for v in score)
