class Solution:
    def minDistance(self, height, width, tree, squirrel, nuts):
        def distance(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        total = 0
        saving = None
        for nut in nuts:
            d = distance(tree, nut)
            total += 2 * d
            delta = d - distance(squirrel, nut)
            if saving is None or delta > saving:
                saving = delta
        return total - saving
