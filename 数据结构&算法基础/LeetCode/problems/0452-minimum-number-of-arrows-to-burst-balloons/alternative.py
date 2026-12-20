from operator import itemgetter


class Solution:
    def findMinArrowShots(self, points):
        points.sort(key=itemgetter(0))
        end = points[0][1]
        count = 1
        for left, right in points:
            if left > end:
                count += 1
                end = right
            elif right < end:
                end = right
        return count
