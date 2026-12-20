class Solution:
    def outerTrees(self, trees):
        def cross(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        def chain(points):
            stack = []
            for p in points:
                while len(stack) > 1 and cross(stack[-2], stack[-1], p) < 0:
                    stack.pop()
                stack.append(p)
            return stack

        pts = sorted(trees)
        if len(pts) < 4:
            return pts
        res = chain(pts)[:-1] + chain(reversed(pts))[:-1]
        return [list(p) for p in dict.fromkeys(map(tuple, res))]
