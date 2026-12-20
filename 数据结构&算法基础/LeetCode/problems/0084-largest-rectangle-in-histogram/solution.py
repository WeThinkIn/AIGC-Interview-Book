class Solution:
    def largestRectangleArea(self, heights):
        stack = [-1]
        best = 0
        for i in range(len(heights) + 1):
            h = heights[i] if i < len(heights) else 0
            while stack[-1] >= 0 and heights[stack[-1]] >= h:
                bar = stack.pop()
                best = max(best, heights[bar] * (i - stack[-1] - 1))
            stack.append(i)
        return best
