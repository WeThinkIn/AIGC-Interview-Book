class Solution:
    def orangesRotting(self, grid):
        n = len(grid[0])
        rows = len(grid)
        fresh = 0
        front = []
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if v == 1:
                    fresh += 1
                elif v == 2:
                    front.append((i, j))
        minutes = 0
        while fresh and front:
            more = []
            for r, c in front:
                if r and grid[r - 1][c] == 1:
                    grid[r - 1][c] = 2
                    more.append((r - 1, c))
                if r + 1 < rows and grid[r + 1][c] == 1:
                    grid[r + 1][c] = 2
                    more.append((r + 1, c))
                if c and grid[r][c - 1] == 1:
                    grid[r][c - 1] = 2
                    more.append((r, c - 1))
                if c + 1 < n and grid[r][c + 1] == 1:
                    grid[r][c + 1] = 2
                    more.append((r, c + 1))
            minutes += 1
            front = more
            fresh -= len(front)
        return -1 if fresh else minutes
