class Solution:
    def minSideJumps(self, obstacles):
        a, b, c = 1, 0, 1
        inf = len(obstacles) + 1
        for x in obstacles:
            if x == 1:
                a = inf
            elif x == 2:
                b = inf
            elif x == 3:
                c = inf
            v = min(a, b, c) + 1
            if x != 1 and v < a:
                a = v
            if x != 2 and v < b:
                b = v
            if x != 3 and v < c:
                c = v
        return min(a, b, c)
