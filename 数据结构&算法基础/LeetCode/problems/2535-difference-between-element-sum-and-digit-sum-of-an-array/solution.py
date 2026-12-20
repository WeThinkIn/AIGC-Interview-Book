class Solution:
    def differenceOfSum(self, nums):
        total = 0
        for x in nums:
            while x >= 10:
                x //= 10
                total += 9 * x
        return total
