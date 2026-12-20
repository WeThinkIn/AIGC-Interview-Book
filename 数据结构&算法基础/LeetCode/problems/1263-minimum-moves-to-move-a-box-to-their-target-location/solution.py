class Solution:
    def minPushBox(self, grid):
        m, n = len(grid), len(grid[0])
        floor = set()
        for i, row in enumerate(grid):
            for j, c in enumerate(row):
                if c != "#":
                    floor.add((i, j))
                if c == "S":
                    player = i, j
                if c == "T":
                    goal = i, j
                if c == "B":
                    box = i, j
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
        q = [(box, player, 0)]
        seen = {(box, player)}
        for b, p, d in q:
            if b == goal:
                return d
            reach = {p}
            todo = [p]
            for i, j in todo:
                for x, y in directions:
                    v = (i + x, j + y)
                    if v != b and v in floor and v not in reach:
                        reach.add(v)
                        todo.append(v)
            i, j = b
            for x, y in directions:
                dest = i + x, j + y
                if dest in floor and (i - x, j - y) in reach and (dest, b) not in seen:
                    seen.add((dest, b))
                    q.append((dest, b, d + 1))
        return -1
