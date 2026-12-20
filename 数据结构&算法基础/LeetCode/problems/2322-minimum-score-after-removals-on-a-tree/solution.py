class Solution:
    def minimumScore(self, nums, edges):
        n = len(nums)
        graph = [[] for _ in nums]
        for u, v in edges:
            graph[u].append(v)
            graph[v].append(u)
        parent = [-1] * n
        order = []
        stack = [0]
        while stack:
            u = stack.pop()
            order.append(u)
            for v in graph[u]:
                if v != parent[u]:
                    parent[v] = u
                    stack.append(v)
        size = [1] * n
        sub = nums.copy()
        for i in range(n - 1, 0, -1):
            u = order[i]
            p = parent[u]
            sub[p] ^= sub[u]
            size[p] += size[u]
        total = sub[0]
        best = float("inf")
        for i in range(1, n - 1):
            u = order[i]
            s = sub[u]
            for j in range(i + 1, n):
                b = sub[order[j]]
                if j < i + size[u]:
                    a, c = s ^ b, total ^ s
                else:
                    a, c = s, total ^ s ^ b
                diff = max(a, b, c) - min(a, b, c)
                if diff < best:
                    best = diff
                    if not best:
                        return 0
        return best
