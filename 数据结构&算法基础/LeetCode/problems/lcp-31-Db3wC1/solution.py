class Solution:
    def escapeMaze(self, maze: list[list[str]]) -> bool:
        h, w = len(maze[0]), len(maze[0][0])
        if h + w - 2 >= len(maze):
            return False
        stride = w + 1
        valid = sum(((1 << w) - 1) << (i * stride) for i in range(h))
        goal = 1 << ((h - 1) * stride + w - 1)
        if goal == 1:
            return True

        def move(bits):
            return (
                bits | bits << 1 | bits >> 1 | bits >> stride | bits << stride
            ) & valid

        fresh, temp, fixed, both = 1, 0, 0, 0
        stay, stay_used = 0, 0
        for level in maze[1:]:
            floor = int("0".join(level)[::-1].replace(".", "1").replace("#", "0"), 2)
            a, b = move(fresh), move(temp)
            c, d = move(fixed | stay), move(both | stay_used)
            stay |= a
            stay_used |= b
            fresh = a & floor
            temp = a | (b & floor)
            fixed = c & floor
            both = c | (d & floor)
            if (fresh | temp | fixed | both | stay | stay_used) & goal:
                return True
        return False
