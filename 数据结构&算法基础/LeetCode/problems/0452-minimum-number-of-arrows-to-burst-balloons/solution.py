class Solution:
    def findMinArrowShots(self, points):
        points.sort(key=lambda p: p[1])
        last = float("-inf")
        ans = 0
        for x, y in points:
            if x > last:
                last = y
                ans += 1
        return ans
