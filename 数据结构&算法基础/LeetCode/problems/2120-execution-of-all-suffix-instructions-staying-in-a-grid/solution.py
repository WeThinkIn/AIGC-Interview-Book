class Solution:
    def executeInstructions(self, n, startPos, s):
        steps = {"L": (0, -1), "R": (0, 1), "U": (-1, 0), "D": (1, 0)}
        r, c = startPos
        m = len(s)
        ans = [0] * m
        x = y = 0
        rows, cols = {}, {}
        for i in range(m - 1, -1, -1):
            rows[x] = cols[y] = i + 1
            dx, dy = steps[s[i]]
            x -= dx
            y -= dy
            end = min(
                rows.get(x - r - 1, m + 1),
                rows.get(x + n - r, m + 1),
                cols.get(y - c - 1, m + 1),
                cols.get(y + n - c, m + 1),
            )
            ans[i] = end - i - 1
        return ans
