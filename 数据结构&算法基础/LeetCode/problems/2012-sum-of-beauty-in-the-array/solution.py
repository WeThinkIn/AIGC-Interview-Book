class Solution:
    def sumOfBeauties(self, nums):
        n = len(nums)
        suffix = [nums[-1]] * n
        for i in range(n - 2, 0, -1):
            suffix[i] = min(suffix[i + 1], nums[i])
        high = nums[0]
        total = 0
        for i in range(1, n - 1):
            x = nums[i]
            if high < x < suffix[i + 1]:
                total += 2
            elif nums[i - 1] < x < nums[i + 1]:
                total += 1
            if x > high:
                high = x
        return total
