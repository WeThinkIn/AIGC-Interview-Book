class Solution:
    def subArrayRanges(self, nums):
        def contribution(high):
            stack = [-1]
            res = 0
            for i in range(len(nums) + 1):
                while len(stack) > 1 and (
                    i == len(nums)
                    or (
                        nums[stack[-1]] <= nums[i]
                        if high
                        else nums[stack[-1]] >= nums[i]
                    )
                ):
                    j = stack.pop()
                    res += nums[j] * (j - stack[-1]) * (i - j)
                stack.append(i)
            return res

        return contribution(True) - contribution(False)
