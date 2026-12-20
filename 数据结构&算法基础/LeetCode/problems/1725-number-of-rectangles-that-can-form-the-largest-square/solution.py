class Solution:
    def countGoodRectangles(self, rectangles):
        best = count = 0
        for a, b in rectangles:
            side = min(a, b)
            if side > best:
                best, count = side, 1
            elif side == best:
                count += 1
        return count
