class Solution:
    def validSubarraySize(self, nums, threshold):
        stack = [-1]
        n = len(nums)
        for i in range(n + 1):
            while len(stack) > 1 and (i == n or nums[stack[-1]] >= nums[i]):
                x = nums[stack.pop()]
                length = i - stack[-1] - 1
                if x * length > threshold:
                    return length
            stack.append(i)
        return -1
