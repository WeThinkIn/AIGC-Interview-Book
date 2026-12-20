class Solution:
    def canFinish(self, numCourses: int, prerequisites: list[list[int]]) -> bool:
        graph = [[] for _ in range(numCourses)]
        for course, prerequisite in prerequisites:
            graph[course].append(prerequisite)

        # 0 为未访问，1 为当前路径，2 为已经完成检查。
        state = bytearray(numCourses)
        for start in range(numCourses):
            if state[start]:
                continue
            state[start] = 1
            stack = [(start, iter(graph[start]))]
            while stack:
                node, edges = stack[-1]
                for child in edges:
                    if state[child] == 1:
                        return False
                    if state[child] == 0:
                        state[child] = 1
                        stack.append((child, iter(graph[child])))
                        break
                else:
                    state[node] = 2
                    stack.pop()
        return True
