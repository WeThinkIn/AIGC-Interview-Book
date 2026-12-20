from collections import defaultdict


class Solution:
    def calcEquation(self, equations, values, queries):
        graph = defaultdict(list)
        for (a, b), x in zip(equations, values):
            graph[a].append((b, x))
            graph[b].append((a, 1 / x))
        group = {}
        ratio = {}
        for start in graph:
            if start in group:
                continue
            group[start] = start
            ratio[start] = 1.0
            todo = [start]
            for u in todo:
                for v, w in graph[u]:
                    if v not in group:
                        group[v] = start
                        ratio[v] = ratio[u] / w
                        todo.append(v)
        return [
            ratio[a] / ratio[b] if a in group and group[a] == group.get(b) else -1.0
            for a, b in queries
        ]
