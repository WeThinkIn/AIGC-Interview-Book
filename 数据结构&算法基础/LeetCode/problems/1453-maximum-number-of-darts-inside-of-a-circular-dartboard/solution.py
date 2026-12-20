class Solution:
    def numPoints(self, darts, r):
        best = 1
        for i, (a, b) in enumerate(darts):
            near = []
            for x, y in darts:
                u, v = x - a, y - b
                d = u * u + v * v
                if d <= 4 * r * r:
                    near.append((u, v, d))
            if len(near) <= best:
                continue
            for x, y in darts[i + 1 :]:
                dx, dy = x - a, y - b
                gap = dx * dx + dy * dy
                q = 4 * r * r - gap
                if q < 0:
                    continue
                plus = minus = 0
                for u, v, d in near:
                    lhs = d - u * dx - v * dy
                    cross = dx * v - dy * u
                    diff = lhs * lhs * gap - cross * cross * q
                    if lhs <= 0:
                        plus += cross >= 0 or diff >= 0
                        minus += cross <= 0 or diff >= 0
                    elif diff <= 0:
                        plus += cross > 0
                        minus += cross < 0
                best = max(best, plus, minus)
                if best == len(darts):
                    return best
        return best
