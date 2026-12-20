class Solution:
    def findOrder(self, numCourses, prerequisites):
        adj = [[] for _ in range(numCourses)]
        indeg = [0] * numCourses
        for b, a in prerequisites:
            adj[a].append(b)
            indeg[b] += 1
        order = [i for i, d in enumerate(indeg) if d == 0]
        for u in order:
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    order.append(v)
        return order if len(order) == numCourses else []
