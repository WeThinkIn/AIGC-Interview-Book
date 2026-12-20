class Solution:
    def minDifference(self, nums, queries):
        n = len(nums)
        tree = [0] * n + [1 << x for x in nums]
        for i in range(n - 1, 0, -1):
            tree[i] = tree[2 * i] | tree[2 * i + 1]
        ans = []
        for l, r in queries:
            l += n
            r += n + 1
            mask = 0
            while l < r:
                if l & 1:
                    mask |= tree[l]
                    l += 1
                if r & 1:
                    r -= 1
                    mask |= tree[r]
                l //= 2
                r //= 2
            if not mask & (mask - 1):
                ans.append(-1)
                continue
            gap = 1
            while not mask & (mask >> gap):
                gap += 1
            ans.append(gap)
        return ans
