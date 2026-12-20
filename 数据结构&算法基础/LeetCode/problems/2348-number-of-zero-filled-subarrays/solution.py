class Solution:
    def zeroFilledSubarray(self, nums):
        streak = total = 0
        for x in nums:
            if x:
                streak = 0
            else:
                streak += 1
                total += streak
        return total
