class Solution:
    def averageValue(self, nums):
        total = count = 0
        for x in nums:
            if x % 6 == 0:
                count += 1
                total += x
        return total // count if count else 0
