class Solution:
    def countCollisions(self, directions):
        left = 0
        right = len(directions)
        while left < right and directions[left] == "L":
            left += 1
        while right > left and directions[right - 1] == "R":
            right -= 1
        return right - left - directions.count("S", left, right)
