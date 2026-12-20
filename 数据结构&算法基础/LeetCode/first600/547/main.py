class Solution:
    def findCircleNum(self, isConnected):
        visited = bytearray(len(isConnected))
        total = 0
        for i in range(len(visited)):
            if visited[i]:
                continue
            total += 1
            visited[i] = 1
            stack = [i]
            while stack:
                u = stack.pop()
                for v, edge in enumerate(isConnected[u]):
                    if edge and not visited[v]:
                        visited[v] = 1
                        stack.append(v)
        return total
