from math import hypot, sqrt


class Solution:
    def getMinDistSum(self, positions):
        xs, ys = zip(*positions)
        a, b = min(xs), max(xs)
        c, d = min(ys), max(ys)
        ratio = (sqrt(5) - 1) / 2

        def minimize(fun, l, r):
            if l == r:
                return fun(l)
            x = r - ratio * (r - l)
            y = l + ratio * (r - l)
            fx, fy = fun(x), fun(y)
            while r - l > 1e-9:
                if fx < fy:
                    r, y, fy = y, x, fx
                    x = r - ratio * (r - l)
                    fx = fun(x)
                else:
                    l, x, fx = x, y, fy
                    y = l + ratio * (r - l)
                    fy = fun(y)
            return min(fx, fy)

        def column(x):
            return minimize(
                lambda y: sum(hypot(u - x, v - y) for u, v in positions), c, d
            )

        return minimize(column, a, b)
