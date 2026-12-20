class Solution:
    def rotateTheBox(self, boxGrid):
        m, n = len(boxGrid), len(boxGrid[0])
        out = [["."] * m for _ in range(n)]
        for i, row in enumerate(boxGrid):
            end = n - 1
            for j in range(n - 1, -1, -1):
                if row[j] == "*":
                    out[j][m - 1 - i] = "*"
                    end = j - 1
                elif row[j] == "#":
                    out[end][m - 1 - i] = "#"
                    end -= 1
        return out
