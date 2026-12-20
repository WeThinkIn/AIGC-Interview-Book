from collections import defaultdict, deque


class Solution:
    def sortItems(self, n, m, group, beforeItems):
        owner = group[:]
        for i, g in enumerate(owner):
            if g < 0:
                owner[i] = m
                m += 1
        groups = [[] for _ in range(m)]
        items = [[] for _ in range(n)]
        gd = [0] * m
        ind = [0] * n
        for v, sources in enumerate(beforeItems):
            for u in sources:
                if owner[u] == owner[v]:
                    items[u].append(v)
                    ind[v] += 1
                else:
                    groups[owner[u]].append(owner[v])
                    gd[owner[v]] += 1

        def topo(edges, degree):
            ready = deque(i for i, d in enumerate(degree) if d == 0)
            order = []
            while ready:
                u = ready.popleft()
                order.append(u)
                for v in edges[u]:
                    degree[v] -= 1
                    if degree[v] == 0:
                        ready.append(v)
            return order

        gorder = topo(groups, gd)
        iorder = topo(items, ind)
        if len(gorder) != m or len(iorder) != n:
            return []
        by_group = defaultdict(list)
        for i in iorder:
            by_group[owner[i]].append(i)
        return [v for g in gorder for v in by_group[g]]
