class Solution:
    def maxArea(self, height: list[int]) -> int:
        left, right = 0, len(height) - 1
        best = 0
        while left < right:
            short = min(height[left], height[right])
            best = max(best, short * (right - left))
            # 宽度只会缩小，高度不超过旧短边的候选都可以跳过。
            while left < right and height[left] <= short:
                left += 1
            while left < right and height[right] <= short:
                right -= 1
        return best
