class Solution:
    def isBipartite(self, graph):
        color = [0] * len(graph)
        for i, c in enumerate(color):
            if c:
                continue
            color[i] = 1
            stack = [i]
            while stack:
                u = stack.pop()
                for v in graph[u]:
                    if color[v] == color[u]:
                        return False
                    if not color[v]:
                        color[v] = -color[u]
                        stack.append(v)
        return True
