class Solution:
    def robot(self, command, obstacles, x, y):
        dx = dy = 0
        path = {(0, 0)}
        for c in command:
            if c == "U":
                dy += 1
            else:
                dx += 1
            path.add((dx, dy))

        def hit(a, b):
            turns = min(a // dx, b // dy)
            return (a - turns * dx, b - turns * dy) in path

        if not hit(x, y):
            return False
        return not any(a <= x and b <= y and hit(a, b) for a, b in obstacles)
