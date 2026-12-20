class Solution:
    def nextGreaterElements(self, nums):
        n = len(nums)
        out = [-1] * n
        stack = []
        for i, x in enumerate(nums):
            while stack and nums[stack[-1]] < x:
                out[stack.pop()] = x
            stack.append(i)
        for x in nums:
            while stack and nums[stack[-1]] < x:
                out[stack.pop()] = x
            if not stack:
                break
        return out
