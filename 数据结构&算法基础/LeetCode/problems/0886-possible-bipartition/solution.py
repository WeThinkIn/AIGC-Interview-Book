class Solution:
    def possibleBipartition(self, n, dislikes):
        adj = [[] for _ in range(n + 1)]
        for a, b in dislikes:
            adj[a].append(b)
            adj[b].append(a)
        color = [0] * (n + 1)
        for i in range(1, n + 1):
            if color[i]:
                continue
            color[i] = 1
            todo = [i]
            while todo:
                u = todo.pop()
                for v in adj[u]:
                    if color[v] == color[u]:
                        return False
                    if not color[v]:
                        color[v] = -color[u]
                        todo.append(v)
        return True
