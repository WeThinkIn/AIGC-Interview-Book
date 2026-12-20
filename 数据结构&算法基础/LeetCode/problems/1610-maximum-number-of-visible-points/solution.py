from math import atan2, pi, radians


class Solution:
    def visiblePoints(self, points, angle, location):
        a, b = location
        dirs = []
        same = 0
        for x, y in points:
            if x == a and y == b:
                same += 1
            else:
                dirs.append(atan2(y - b, x - a))
        dirs.sort()
        n = len(dirs)
        dirs.extend([x + 2 * pi for x in dirs])
        span = radians(angle) + 1e-12
        best = left = 0
        for j, x in enumerate(dirs):
            while x - dirs[left] > span or j - left >= n:
                left += 1
            best = max(best, j - left + 1)
        return best + same
