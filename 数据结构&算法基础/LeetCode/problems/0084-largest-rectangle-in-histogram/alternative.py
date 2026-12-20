class Solution:
    def largestRectangleArea(self, heights):
        best = 0
        stack = [(-1, 0)]
        for i, x in enumerate(heights):
            start = i
            while stack[-1][1] > x:
                start, h = stack.pop()
                area = h * (i - start)
                if area > best:
                    best = area
            if stack[-1][1] < x:
                stack.append((start, x))
        end = len(heights)
        for start, h in stack:
            area = h * (end - start)
            if area > best:
                best = area
        return best
