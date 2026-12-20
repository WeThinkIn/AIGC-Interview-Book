from math import comb


class Solution:
    def numOfWays(self, nums):
        mod = 1000000007
        n = len(nums)
        rank = [0] * (n + 1)
        for i, x in enumerate(nums):
            rank[x] = i
        stack = []
        left = [0] * (n + 1)
        right = [0] * (n + 1)
        for x in range(1, n + 1):
            while stack and rank[stack[-1]] > rank[x]:
                left[x] = stack.pop()
            if stack:
                right[stack[-1]] = x
            stack.append(x)
        size = [0] * (n + 1)
        ans = 1
        for x in reversed(nums):
            a, b = size[left[x]], size[right[x]]
            size[x] = a + b + 1
            ans = ans * comb(a + b, a) % mod
        return (ans - 1) % mod
