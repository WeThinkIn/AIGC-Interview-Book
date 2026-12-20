from functools import reduce
from operator import or_


class Solution:
    def countMaxOrSubsets(self, nums):
        goal = reduce(or_, nums)
        n = len(nums)

        def dfs(i, v):
            if v == goal:
                return 1 << (n - i)
            if i == n:
                return 0
            return dfs(i + 1, v | nums[i]) + dfs(i + 1, v)

        return dfs(0, 0)
