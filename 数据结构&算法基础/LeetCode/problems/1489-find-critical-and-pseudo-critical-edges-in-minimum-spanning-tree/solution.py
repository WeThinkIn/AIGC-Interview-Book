from collections import defaultdict
from itertools import groupby


class Solution:
    def findCriticalAndPseudoCriticalEdges(self, n, edges):
        parent = [-1] * n

        def root(i):
            while parent[i] >= 0:
                if parent[parent[i]] >= 0:
                    parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(x, y):
            a, b = root(x), root(y)
            if a == b:
                return
            if parent[a] > parent[b]:
                a, b = b, a
            parent[a] += parent[b]
            parent[b] = a

        must = []
        optional = []
        ordered = sorted((w, a, b, i) for i, (a, b, w) in enumerate(edges))
        for _, bucket in groupby(ordered, key=lambda row: row[0]):
            graph = defaultdict(list)
            pending = []
            for w, a, b, i in bucket:
                u, v = root(a), root(b)
                if u == v:
                    continue
                graph[u].append((v, i))
                graph[v].append((u, i))
                pending.append((u, v, i))
            time = {}
            low = {}
            bridges = set()

            def visit(u, edge):
                time[u] = low[u] = len(time)
                for v, e in graph[u]:
                    if e == edge:
                        continue
                    if v in time:
                        low[u] = min(low[u], time[v])
                    else:
                        visit(v, e)
                        low[u] = min(low[u], low[v])
                        if low[v] > time[u]:
                            bridges.add(e)

            for u in graph:
                if u not in time:
                    visit(u, -1)
            for a, b, i in pending:
                (must if i in bridges else optional).append(i)
                join(a, b)
        return [must, optional]
