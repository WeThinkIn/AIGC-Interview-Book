class Solution:
    def isRobotBounded(self, instructions):
        x = y = d = 0
        dirs = ((0, 1), (1, 0), (0, -1), (-1, 0))
        for c in instructions:
            if c == "G":
                dx, dy = dirs[d]
                x += dx
                y += dy
            elif c == "R":
                d = (d + 1) % 4
            else:
                d = (d - 1) % 4
        return (x == 0 and y == 0) or d != 0
