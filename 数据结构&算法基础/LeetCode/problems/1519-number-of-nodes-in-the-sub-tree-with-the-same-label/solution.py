class Solution:
    def countSubTrees(self, n, edges, labels):
        adj = [[] for _ in range(n)]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        count = [0] * 26
        ans = [0] * n
        stack = [(0, -1)]
        while stack:
            u, p = stack.pop()
            if u < 0:
                v = ~u
                ans[v] = count[ord(labels[v]) - 97] - ans[v]
                continue
            key = ord(labels[u]) - 97
            ans[u] = count[key]
            count[key] += 1
            stack.append((~u, p))
            for v in adj[u]:
                if v != p:
                    stack.append((v, u))
        return ans
