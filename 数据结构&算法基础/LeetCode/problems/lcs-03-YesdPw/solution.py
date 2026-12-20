class Solution:
    def largestArea(self, grid):
        m, n = len(grid), len(grid[0])
        width = n + 2
        border = "0" * width
        cells = list(border + "".join("0" + row + "0" for row in grid) + border)
        directions = (-1, 1, -width, width)
        best = 0
        for start, color in enumerate(cells):
            if color == "0" or color == "#":
                continue
            stack = [start]
            cells[start] = "#"
            area = 0
            closed = True
            while stack:
                x = stack.pop()
                area += 1
                for d in directions:
                    y = x + d
                    if cells[y] == "0":
                        closed = False
                    elif cells[y] == color:
                        cells[y] = "#"
                        stack.append(y)
            if closed and area > best:
                best = area
        return best
