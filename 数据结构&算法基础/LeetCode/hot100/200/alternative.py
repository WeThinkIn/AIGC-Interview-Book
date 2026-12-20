class Solution:
    def numIslands(self, grid: list[list[str]]) -> int:
        if not grid or not grid[0]:
            return 0
        rows, cols = len(grid), len(grid[0])
        seen = [bytearray(cols) for _ in grid]
        count = 0
        for i, row in enumerate(grid):
            for j, cell in enumerate(row):
                if cell != "1" or seen[i][j]:
                    continue
                count += 1
                stack = [(i, j)]
                seen[i][j] = 1
                while stack:
                    x, y = stack.pop()
                    for r, c in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                        if (0 <= r < rows and 0 <= c < cols and
                                not seen[r][c] and grid[r][c] == "1"):
                            seen[r][c] = 1
                            stack.append((r, c))
        return count
