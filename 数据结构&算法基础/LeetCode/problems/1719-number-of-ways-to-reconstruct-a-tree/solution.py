from collections import defaultdict


class Solution:
    def checkWays(self, pairs):
        near = defaultdict(set)
        for x, y in pairs:
            near[x].add(y)
            near[y].add(x)
        order = sorted(near, key=lambda x: len(near[x]), reverse=True)
        if len(near[order[0]]) != len(order) - 1:
            return 0
        parent = {}
        ways = 1
        for u in order:
            if u in parent:
                p = parent[u]
                if not near[u].issubset(near[p] | {p}):
                    return 0
                if len(near[u]) == len(near[p]):
                    ways = 2
            for v in near[u]:
                parent[v] = u
        return ways
