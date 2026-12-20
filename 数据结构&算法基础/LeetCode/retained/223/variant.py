class Solution:
    def computeArea(self, ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
        area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1)
        if ax1 > bx1:
            ax2, bx1, bx2 = bx2, ax1, ax2
        if ax2 <= bx1:
            return area
        if ay1 > by1:
            ay2, by1, by2 = by2, ay1, ay2
        if ay2 <= by1:
            return area
        return area - ((ax2 if ax2 < bx2 else bx2) - bx1) * (
            (ay2 if ay2 < by2 else by2) - by1
        )
