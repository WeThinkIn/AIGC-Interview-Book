class Solution:
    def minDominoRotations(self, tops, bottoms):
        n = len(tops)
        for goal in (tops[0], bottoms[0]):
            up = down = 0
            for a, b in zip(tops, bottoms):
                if a != goal and b != goal:
                    break
                up += a != goal
                down += b != goal
            else:
                return min(up, down)
        return -1
