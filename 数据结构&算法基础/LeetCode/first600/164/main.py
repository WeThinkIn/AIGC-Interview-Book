class Solution:
    def maximumGap(self, nums):
        n = len(nums)
        if n < 2:
            return 0
        low, high = min(nums), max(nums)
        if low == high:
            return 0
        width = (high - low + n - 2) // (n - 1)
        size = (high - low) // width + 1
        mins, maxs = [high + 1] * size, [low - 1] * size
        for x in nums:
            i = (x - low) // width
            if x < mins[i]:
                mins[i] = x
            if x > maxs[i]:
                maxs[i] = x
        prev = low
        ans = 0
        for a, b in zip(mins, maxs):
            if a <= b:
                ans = max(ans, a - prev)
                prev = b
        return ans
