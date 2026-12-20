class Solution:
    def visitOrder(self, points: list[list[int]], direction: str) -> list[int]:
        current = min(range(len(points)), key=points.__getitem__)
        remaining = [i for i in range(len(points)) if i != current]
        answer = [current]
        for turn in direction:
            x, y = points[current]
            pick = remaining[0]
            dx, dy = points[pick][0] - x, points[pick][1] - y
            for v in remaining:
                a, b = points[v][0] - x, points[v][1] - y
                cross = dx * b - dy * a
                if (turn == "L" and cross < 0) or (turn == "R" and cross > 0):
                    pick, dx, dy = v, a, b
            remaining.remove(pick)
            answer.append(pick)
            current = pick
        return answer + remaining
