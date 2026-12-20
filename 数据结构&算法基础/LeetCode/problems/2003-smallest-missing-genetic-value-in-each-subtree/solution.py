class Solution:
    def smallestMissingValueSubtree(self, parents, nums):
        n = len(nums)
        ans = [1] * n
        if 1 not in nums:
            return ans
        children = [[] for _ in nums]
        for i in range(1, n):
            children[parents[i]].append(i)
        seen = bytearray(n + 2)
        v = nums.index(1)
        prev = -1
        missing = 1
        while v >= 0:
            stack = [v]
            while stack:
                x = stack.pop()
                if nums[x] <= n:
                    seen[nums[x]] = 1
                for u in children[x]:
                    if u != prev:
                        stack.append(u)
            while seen[missing]:
                missing += 1
            ans[v] = missing
            prev, v = v, parents[v]
        return ans
