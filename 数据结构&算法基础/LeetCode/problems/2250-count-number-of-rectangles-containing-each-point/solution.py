from bisect import bisect_left


class Solution:
    def countRectangles(self, rectangles, points):
        buckets = [[] for _ in range(101)]
        for w, h in rectangles:
            buckets[h].append(w)
        for widths in buckets:
            widths.sort()
        result = []
        for x, y in points:
            count = 0
            for h in range(y, 101):
                widths = buckets[h]
                count += len(widths) - bisect_left(widths, x)
            result.append(count)
        return result
