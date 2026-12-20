class Solution:
    def allPathsSourceTarget(self, graph):
        target = len(graph) - 1
        path = [0]
        paths = []

        def dfs(u):
            if u == target:
                paths.append(path[:])
                return
            for v in graph[u]:
                path.append(v)
                dfs(v)
                path.pop()

        dfs(0)
        return paths
