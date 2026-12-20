class Solution:
    def isEscapePossible(self, blocked, source, target):
        walls = set(map(tuple, blocked))
        limit = len(walls) * (len(walls) - 1) // 2

        def open_area(start, goal):
            seen = {start}
            q = [start]
            for i, j in q:
                if len(seen) > limit:
                    return True
                for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if not (0 <= x < 1000000 and 0 <= y < 1000000):
                        continue
                    spot = x, y
                    if spot == goal:
                        return True
                    if spot not in walls and spot not in seen:
                        seen.add(spot)
                        q.append(spot)
            return False

        a, b = tuple(source), tuple(target)
        return open_area(a, b) and open_area(b, a)
