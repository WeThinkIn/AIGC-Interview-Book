class Solution:
    def trap(self, height: list[int]) -> int:
        if not height:
            return 0
        peak = height.index(max(height))
        water = level = 0
        for i in range(peak):
            x = height[i]
            if x > level:
                level = x
            else:
                water += level - x
        level = 0
        for i in range(len(height) - 1, peak, -1):
            x = height[i]
            if x > level:
                level = x
            else:
                water += level - x
        return water
