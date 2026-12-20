from collections import Counter


class Solution:
    def countPairs(self, n, edges, queries):
        deg = [0] * n
        shared = Counter()
        for u, v in edges:
            u -= 1
            v -= 1
            deg[u] += 1
            deg[v] += 1
            if u > v:
                u, v = v, u
            shared[u, v] += 1
        freq = list(Counter(deg).items())
        counts = [0] * (2 * len(edges) + 2)
        for i, (a, x) in enumerate(freq):
            counts[2 * a] += x * (x - 1) // 2
            for j in range(i):
                b, y = freq[j]
                counts[a + b] += x * y
        for (u, v), c in shared.items():
            s = deg[u] + deg[v]
            counts[s] -= 1
            counts[s - c] += 1
        for i in range(len(counts) - 2, -1, -1):
            counts[i] += counts[i + 1]
        return [counts[q + 1] for q in queries]
