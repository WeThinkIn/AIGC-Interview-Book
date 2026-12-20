class Solution:
    def eventualSafeNodes(self, graph):
        parents = [[] for _ in graph]
        degree = [len(row) for row in graph]
        for u, row in enumerate(graph):
            for v in row:
                parents[v].append(u)
        queue = [i for i, d in enumerate(degree) if not d]
        for v in queue:
            for u in parents[v]:
                degree[u] -= 1
                if degree[u] == 0:
                    queue.append(u)
        return [i for i, d in enumerate(degree) if not d]
