from math import sqrt


class Solution:
    def bestCoordinate(self, towers, radius):
        scores = {}
        bound = radius * radius
        for x, y, q in towers:
            if not q:
                continue
            span = min(radius, q - 1)
            for i in range(max(0, x - span), min(50, x + span) + 1):
                for j in range(max(0, y - span), min(50, y + span) + 1):
                    d = (x - i) ** 2 + (y - j) ** 2
                    if d <= bound:
                        v = int(q / (1 + sqrt(d)))
                        if v:
                            scores[i, j] = scores.get((i, j), 0) + v
        return list(min(scores, key=lambda p: (-scores[p], p), default=(0, 0)))
