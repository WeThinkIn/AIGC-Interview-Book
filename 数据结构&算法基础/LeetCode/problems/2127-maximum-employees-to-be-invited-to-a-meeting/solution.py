class Solution:
    def maximumInvitations(self, favorite):
        n = len(favorite)
        deg = [0] * n
        for v in favorite:
            deg[v] += 1
        depth = [1] * n
        queue = [i for i, x in enumerate(deg) if not x]
        for u in queue:
            v = favorite[u]
            depth[v] = max(depth[v], depth[u] + 1)
            deg[v] -= 1
            if not deg[v]:
                queue.append(v)
        pairs = longest = 0
        for u in range(n):
            if not deg[u]:
                continue
            v = favorite[u]
            if favorite[v] == u:
                pairs += depth[u] + depth[v]
                deg[u] = deg[v] = 0
            else:
                length = 0
                while deg[u]:
                    deg[u] = 0
                    length += 1
                    u = favorite[u]
                longest = max(longest, length)
        return max(pairs, longest)
