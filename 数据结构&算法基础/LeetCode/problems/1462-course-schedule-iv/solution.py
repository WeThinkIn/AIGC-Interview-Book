from collections import deque


class Solution:
    def checkIfPrerequisite(self, numCourses, prerequisites, queries):
        edges = [[] for _ in range(numCourses)]
        degree = [0] * numCourses
        prior = [0] * numCourses
        for a, b in prerequisites:
            edges[a].append(b)
            degree[b] += 1
        todo = deque(i for i, d in enumerate(degree) if d == 0)
        while todo:
            u = todo.popleft()
            mask = prior[u] | (1 << u)
            for v in edges[u]:
                prior[v] |= mask
                degree[v] -= 1
                if degree[v] == 0:
                    todo.append(v)
        return [bool(prior[v] & (1 << u)) for u, v in queries]
