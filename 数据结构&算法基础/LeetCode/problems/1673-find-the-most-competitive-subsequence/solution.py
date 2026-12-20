class Solution:
    def mostCompetitive(self, nums, k):
        remove = len(nums) - k
        stack = []
        for x in nums:
            while remove and stack and stack[-1] > x:
                stack.pop()
                remove -= 1
            if len(stack) < k:
                stack.append(x)
            else:
                remove -= 1
        return stack
