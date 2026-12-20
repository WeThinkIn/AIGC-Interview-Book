class Solution:
    def isRectangleCover(self, rectangles):
        area = 0
        corners = set()
        left = bottom = float("inf")
        right = top = float("-inf")
        for x, y, u, v in rectangles:
            left = min(left, x)
            bottom = min(bottom, y)
            right = max(right, u)
            top = max(top, v)
            area += (u - x) * (v - y)
            corners.symmetric_difference_update(((x, y), (x, v), (u, y), (u, v)))
        return area == (right - left) * (top - bottom) and corners == {
            (left, bottom),
            (left, top),
            (right, bottom),
            (right, top),
        }
