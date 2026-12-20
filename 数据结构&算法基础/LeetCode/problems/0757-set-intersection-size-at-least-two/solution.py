class Solution:
    def intersectionSizeTwo(self, intervals):
        a = b = -1
        size = 0
        for left, right in sorted(intervals, key=lambda r: (r[1], -r[0])):
            if left > b:
                a, b = right - 1, right
                size += 2
            elif left > a:
                a, b = b, right
                size += 1
        return size
