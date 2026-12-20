class Solution:
    def permute(self, nums):
        result = []

        def visit(start):
            if start == len(nums):
                result.append(nums.copy())
                return
            for j in range(start, len(nums)):
                nums[start], nums[j] = nums[j], nums[start]
                visit(start + 1)
                nums[start], nums[j] = nums[j], nums[start]

        visit(0)
        return result
