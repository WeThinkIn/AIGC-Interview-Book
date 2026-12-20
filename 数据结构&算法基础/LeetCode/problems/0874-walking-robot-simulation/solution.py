class Solution:
    def robotSim(self, commands, obstacles):
        blocked = set(map(tuple, obstacles))
        directions = ((0, 1), (1, 0), (0, -1), (-1, 0))
        x = y = facing = best = 0
        for command in commands:
            if command < 0:
                facing = (facing + (1 if command == -1 else -1)) % 4
                continue
            dx, dy = directions[facing]
            for _ in range(command):
                if (x + dx, y + dy) in blocked:
                    break
                x += dx
                y += dy
            best = max(best, x * x + y * y)
        return best
