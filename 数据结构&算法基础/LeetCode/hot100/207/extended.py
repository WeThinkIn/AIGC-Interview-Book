class Solution:
    def canFinish(self, numCourses, prerequisites):
        edges = {}
        pending = {}
        for course, requisite in prerequisites:
            if requisite in edges:
                edges[requisite].append(course)
            else:
                edges[requisite] = [course]
            pending[course] = pending.get(course, 0) + 1
        ready = [v for v in edges if v not in pending]
        while ready:
            for course in edges[ready.pop()]:
                n = pending[course] - 1
                if n:
                    pending[course] = n
                else:
                    del pending[course]
                    if course in edges:
                        ready.append(course)
        return not pending
