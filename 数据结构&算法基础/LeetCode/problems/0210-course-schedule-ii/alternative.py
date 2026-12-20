class Solution:
    def findOrder(self, numCourses, prerequisites):
        g = [[] for _ in range(numCourses)]
        for b, a in prerequisites:
            g[b].append(a)
        color = bytearray(numCourses)
        out = []
        for i in range(numCourses):
            if color[i]:
                continue
            todo = [i]
            while todo:
                x = todo.pop()
                if x < 0:
                    color[~x] = 2
                    out.append(~x)
                elif color[x] == 1:
                    return []
                elif not color[x]:
                    color[x] = 1
                    todo.append(~x)
                    todo.extend(g[x])
        return out
