class Solution:
    def maximalRectangle(self, matrix: list[str]) -> int:
        if not matrix:
            return 0
        cols = len(matrix[0])
        heights = [0] * (cols + 1)
        best = 0
        for row in matrix:
            stack = [-1]
            for j in range(cols + 1):
                if j < cols:
                    heights[j] = heights[j] + 1 if row[j] == "1" else 0
                while heights[stack[-1]] > heights[j]:
                    h = heights[stack.pop()]
                    area = h * (j - stack[-1] - 1)
                    if area > best:
                        best = area
                stack.append(j)
        return best
