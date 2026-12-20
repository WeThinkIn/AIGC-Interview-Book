class Solution:
    def maxArea(self, height: list[int]) -> int:
        i, j = 0, len(height) - 1
        best = 0
        while i < j:
            left, right = height[i], height[j]
            width = j - i
            if left <= right:
                area = left * width
                i += 1
            else:
                area = right * width
                j -= 1
            if area > best:
                best = area
        return best
