from math import gcd


class Solution:
    def getCoprimes(self, nums, edges):
        n = len(nums)
        adj = [[] for _ in range(n)]
        for x, y in edges:
            adj[x].append(y)
            adj[y].append(x)
        kinds = set(nums)
        ok = {x: [y for y in kinds if gcd(x, y) == 1] for x in kinds}
        near = [(-1, -1)] * 51
        ans = [-1] * n
        stack = [(0, -1, 0, None)]
        while stack:
            u, p, d, old = stack.pop()
            x = nums[u]
            if old is not None:
                near[x] = old
                continue
            ans[u] = max((near[y] for y in ok[x]), default=(-1, -1))[1]
            stack.append((u, p, d, near[x]))
            near[x] = (d, u)
            for v in adj[u]:
                if v != p:
                    stack.append((v, u, d + 1, None))
        return ans
