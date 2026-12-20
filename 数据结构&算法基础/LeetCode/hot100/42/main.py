class Solution:
    def trap(self, height: list[int]) -> int:
        left, right = 0, len(height) - 1
        low = high = total = 0
        while left <= right:
            if low <= high:
                value = height[left]
                low = max(low, value)
                total += low - value
                left += 1
            else:
                value = height[right]
                high = max(high, value)
                total += high - value
                right -= 1
        return total
