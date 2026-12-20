class Solution:
    def sortColors(self, nums):
        counts = [0, 0, 0]
        for x in nums:
            counts[x] += 1
        i = 0
        for color, count in enumerate(counts):
            for _ in range(count):
                nums[i] = color
                i += 1
