from collections import defaultdict


class Solution:
    def restoreArray(self, adjacentPairs):
        adj = defaultdict(list)
        for x, y in adjacentPairs:
            adj[x].append(y)
            adj[y].append(x)
        head = next(x for x, nb in adj.items() if len(nb) == 1)
        out = [head, adj[head][0]]
        while len(out) < len(adj):
            x, y = adj[out[-1]]
            out.append(y if x == out[-2] else x)
        return out
