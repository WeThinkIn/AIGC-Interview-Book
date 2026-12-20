class Solution:
    def numMagicSquaresInside(self, grid):
        answer = 0
        for i in range(len(grid) - 2):
            for j in range(len(grid[0]) - 2):
                if grid[i + 1][j + 1] != 5:
                    continue
                a, b, c = grid[i][j : j + 3]
                d, e, f = grid[i + 1][j : j + 3]
                g, h, t = grid[i + 2][j : j + 3]
                if {a, b, c, d, e, f, g, h, t} != set(range(1, 10)):
                    continue
                if (
                    a + b + c
                    == d + e + f
                    == g + h + t
                    == a + d + g
                    == b + e + h
                    == c + f + t
                    == a + e + t
                    == c + e + g
                    == 15
                ):
                    answer += 1
        return answer
