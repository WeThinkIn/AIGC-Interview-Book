class Solution:
    def numIslands(self, grid: list[list[str]]) -> int:
        if not grid or not grid[0]:
            return 0
        rows, cols = len(grid), len(grid[0])
        islands = 0
        for row in range(rows):
            for col in range(cols):
                if grid[row][col] != '1':
                    continue
                islands += 1
                grid[row][col] = '0'
                stack = [(row, col)]
                while stack:
                    r, c = stack.pop()
                    if r > 0 and grid[r - 1][c] == '1':
                        grid[r - 1][c] = '0'
                        stack.append((r - 1, c))
                    if r + 1 < rows and grid[r + 1][c] == '1':
                        grid[r + 1][c] = '0'
                        stack.append((r + 1, c))
                    if c > 0 and grid[r][c - 1] == '1':
                        grid[r][c - 1] = '0'
                        stack.append((r, c - 1))
                    if c + 1 < cols and grid[r][c + 1] == '1':
                        grid[r][c + 1] = '0'
                        stack.append((r, c + 1))
        return islands
